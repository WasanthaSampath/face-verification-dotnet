using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

/// <summary>
/// 1-to-1 Face Verification using SFace + YuNet, both run via ONNX Runtime.
/// No FaceDetectorYN binding needed — YuNet is invoked directly as an ONNX model.
///
/// Models (place next to the exe):
///   face_recognition_sface_2021dec.onnx  – https://huggingface.co/opencv/face_recognition_sface
///   face_detection_yunet_2023mar.onnx    – https://huggingface.co/opencv/face_detection_yunet
/// </summary>
public class FaceVerifier : IDisposable
{
    // Cosine similarity threshold from the SFace paper; tweak for your use-case.
    // >= 0.363 → same person  (raise to ~0.45 for stricter matching)
    private const float CosineSimilarityThreshold = 0.363f;

    // YuNet expects this fixed input size
    private const int DetectorW = 640;
    private const int DetectorH = 640;

    private readonly InferenceSession _yunetSession;
    private readonly InferenceSession _sfaceSession;

    public FaceVerifier(
        string sfaceModelPath = "face_recognition_sface_2021dec.onnx",
        string yunetModelPath = "face_detection_yunet_2023mar.onnx")
    {
        var opts = new SessionOptions();
        opts.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        _yunetSession = new InferenceSession(yunetModelPath, opts);
        _sfaceSession = new InferenceSession(sfaceModelPath, opts);
    }

    // ── Public API ─────────────────────────────────────────────────────────

    public VerificationResult Verify(string imagePath1, string imagePath2)
    {
        using var img1 = Cv2.ImRead(imagePath1);
        using var img2 = Cv2.ImRead(imagePath2);

        if (img1.Empty()) return Error($"Could not load image: {imagePath1}");
        if (img2.Empty()) return Error($"Could not load image: {imagePath2}");

        return Verify(img1, img2);
    }

    public VerificationResult Verify(Mat image1, Mat image2)
    {
        var emb1 = GetEmbedding(image1);
        var emb2 = GetEmbedding(image2);

        if (emb1 == null) return Error("No face detected in image 1.");
        if (emb2 == null) return Error("No face detected in image 2.");

        float sim = CosineSimilarity(emb1, emb2);
        return new VerificationResult { CosineSimilarity = sim, IsMatch = sim >= CosineSimilarityThreshold };
    }

    // ── Pipeline ───────────────────────────────────────────────────────────

    private float[]? GetEmbedding(Mat image)
    {
        float[]? landmarks = DetectFaceLandmarks(image);
        if (landmarks == null) return null;

        using Mat aligned = AlignFace(image, landmarks);
        return RunSFace(aligned);
    }

    private float[]? GetEmbeddingTimed(Mat image, ref StageTimes t)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        float[]? landmarks = DetectFaceLandmarksTimed(image, ref t);
        t.DetectMs += sw.Elapsed.TotalMilliseconds;
        if (landmarks == null) return null;

        sw.Restart();
        using Mat aligned = AlignFace(image, landmarks);
        t.AlignMs += sw.Elapsed.TotalMilliseconds;

        sw.Restart();
        float[] emb = RunSFaceTimed(aligned, ref t);
        t.EmbedMs += sw.Elapsed.TotalMilliseconds;

        return emb;
    }

    public (VerificationResult Result, VerificationTimings Timings) VerifyTimed(Mat image1, Mat image2)
    {
        var t = new StageTimes();
        var total = System.Diagnostics.Stopwatch.StartNew();

        var emb1 = GetEmbeddingTimed(image1, ref t);
        var emb2 = GetEmbeddingTimed(image2, ref t);

        VerificationResult result;
        if (emb1 == null) result = Error("No face detected in image 1.");
        else if (emb2 == null) result = Error("No face detected in image 2.");
        else
        {
            float sim = CosineSimilarity(emb1, emb2);
            result = new VerificationResult { CosineSimilarity = sim, IsMatch = sim >= CosineSimilarityThreshold };
        }

        return (result, new VerificationTimings
        {
            TotalMs      = total.Elapsed.TotalMilliseconds,
            DetectMs     = t.DetectMs,
            AlignMs      = t.AlignMs,
            EmbedMs      = t.EmbedMs,
            ResizeMs     = t.ResizeMs,
            PixelCopyMs  = t.PixelCopyMs,
            YuNetInferMs = t.YuNetInferMs,
            SFaceInferMs = t.SFaceInferMs,
        });
    }

    private struct StageTimes
    {
        public double DetectMs;
        public double AlignMs;
        public double EmbedMs;
        public double ResizeMs;
        public double PixelCopyMs;
        public double YuNetInferMs;
        public double SFaceInferMs;
    }

    /// <summary>
    /// Run YuNet 2023 via ONNX Runtime. Returns the 5 landmark points (10 floats)
    /// of the highest-confidence detection, or null if no face found.
    ///
    /// The 2023mar model uses a multi-scale YOLOX-style output:
    ///   cls_8/16/32  [1,N,1]  – class logit
    ///   obj_8/16/32  [1,N,1]  – objectness logit
    ///   kps_8/16/32  [1,N,10] – keypoint offsets from grid cell (in stride units)
    /// </summary>
    private float[]? DetectFaceLandmarks(Mat image) => DetectFaceLandmarksTimed(image, ref _noopTimes);
    private static StageTimes _noopTimes;

    private float[]? DetectFaceLandmarksTimed(Mat image, ref StageTimes t)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();

        using Mat resized = new();
        Cv2.Resize(image, resized, new Size(DetectorW, DetectorH));
        t.ResizeMs += sw.Elapsed.TotalMilliseconds; sw.Restart();

        float scaleX = (float)image.Width  / DetectorW;
        float scaleY = (float)image.Height / DetectorH;

        var tensor = MatToChwTensor(resized, DetectorH, DetectorW);
        t.PixelCopyMs += sw.Elapsed.TotalMilliseconds; sw.Restart();

        var inputs = new[] { NamedOnnxValue.CreateFromTensor("input", tensor) };
        using var results = _yunetSession.Run(inputs);
        t.YuNetInferMs += sw.Elapsed.TotalMilliseconds;
        var outputMap = results.ToDictionary(r => r.Name);

        int[] strides = { 8, 16, 32 };
        int   bestAnchor = -1;
        int   bestStride = 0;
        float bestScore  = 0f;

        foreach (int stride in strides)
        {
            var cls = outputMap[$"cls_{stride}"].AsTensor<float>();
            var obj = outputMap[$"obj_{stride}"].AsTensor<float>();
            int n   = cls.Dimensions[1];

            for (int i = 0; i < n; i++)
            {
                float score = Sigmoid(cls[0, i, 0]) * Sigmoid(obj[0, i, 0]);
                if (score > bestScore) { bestScore = score; bestAnchor = i; bestStride = stride; }
            }
        }

        if (bestAnchor < 0 || bestScore < 0.5f) return null;

        int wf = DetectorW / bestStride;
        int gx = bestAnchor % wf;
        int gy = bestAnchor / wf;

        var kps = outputMap[$"kps_{bestStride}"].AsTensor<float>();
        var lm  = new float[10];
        for (int k = 0; k < 5; k++)
        {
            lm[k * 2]     = (kps[0, bestAnchor, k * 2]     + gx) * bestStride * scaleX;
            lm[k * 2 + 1] = (kps[0, bestAnchor, k * 2 + 1] + gy) * bestStride * scaleY;
        }
        return lm;
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    /// <summary>
    /// Warp the face to the canonical SFace 112×112 crop using a partial
    /// affine transform from detected → reference landmarks.
    /// </summary>
    private static Mat AlignFace(Mat image, float[] lm)
    {
        // Reference 112×112 landmarks (ArcFace / SFace standard 5-pt)
        var dst = new Point2f[]
        {
            new(38.2946f, 51.6963f),   // left eye
            new(73.5318f, 51.5014f),   // right eye
            new(56.0252f, 71.7366f),   // nose tip
            new(41.5493f, 92.3655f),   // left mouth corner
            new(70.7299f, 92.2041f),   // right mouth corner
        };

        var src = new Point2f[5];
        for (int i = 0; i < 5; i++)
            src[i] = new Point2f(lm[i * 2], lm[i * 2 + 1]);

        using Mat tform = Cv2.EstimateAffinePartial2D(
            InputArray.Create(src),
            InputArray.Create(dst));

        var aligned = new Mat();
        Cv2.WarpAffine(image, aligned, tform, new Size(112, 112));
        return aligned;
    }

    private float[] RunSFace(Mat aligned) => RunSFaceTimed(aligned, ref _noopTimes);

    private float[] RunSFaceTimed(Mat aligned, ref StageTimes t)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();

        var tensor = MatToChwTensor(aligned, 112, 112);
        t.PixelCopyMs += sw.Elapsed.TotalMilliseconds; sw.Restart();

        var inputs = new[] { NamedOnnxValue.CreateFromTensor("data", tensor) };
        using var results = _sfaceSession.Run(inputs);
        t.SFaceInferMs += sw.Elapsed.TotalMilliseconds;

        float[] emb = results.First().AsEnumerable<float>().ToArray();
        return Normalise(emb);
    }

    // ── Helpers ────────────────────────────────────────────────────────────

    /// <summary>
    /// Converts a BGR uint8 Mat (HWC) to a CHW float32 DenseTensor using only
    /// native OpenCV operations + one bulk MemoryCopy per channel — no managed loop.
    ///   1. ConvertTo CV_32FC3  — vectorised uint8→float (C++ / SIMD)
    ///   2. Split into 3 planes — vectorised channel separation (C++ / SIMD)
    ///   3. Buffer.MemoryCopy   — single bulk copy per plane
    /// </summary>
    private static DenseTensor<float> MatToChwTensor(Mat src, int h, int w)
    {
        int n = h * w;
        var floatData = new float[3 * n];

        using Mat f32 = new();
        src.ConvertTo(f32, MatType.CV_32FC3);

        Cv2.Split(f32, out Mat[] ch);
        try
        {
            unsafe
            {
                fixed (float* dst = floatData)
                for (int c = 0; c < 3; c++)
                    Buffer.MemoryCopy(
                        (void*)ch[c].DataPointer,
                        dst + c * n,
                        n * sizeof(float),
                        n * sizeof(float));
            }
        }
        finally { foreach (var m in ch) m.Dispose(); }

        return new DenseTensor<float>(floatData, new[] { 1, 3, h, w });
    }

    private static float[] Normalise(float[] v)
    {
        float norm = MathF.Sqrt(v.Sum(x => x * x));
        return norm < 1e-10f ? v : v.Select(x => x / norm).ToArray();
    }

    private static float CosineSimilarity(float[] a, float[] b)
        => a.Zip(b, (x, y) => x * y).Sum();

    private static VerificationResult Error(string msg) => new() { Error = msg };

    public void Dispose()
    {
        _yunetSession.Dispose();
        _sfaceSession.Dispose();
    }
}

public record VerificationTimings
{
    public double TotalMs       { get; init; }
    public double DetectMs      { get; init; }
    public double AlignMs       { get; init; }
    public double EmbedMs       { get; init; }
    // sub-stages inside DetectFaceLandmarks (×2 images)
    public double ResizeMs      { get; init; }
    public double PixelCopyMs   { get; init; }
    public double YuNetInferMs  { get; init; }
    public double SFaceInferMs  { get; init; }
}

public class VerificationResult
{
    public bool    IsMatch          { get; init; }
    public float   CosineSimilarity { get; init; }
    public string? Error            { get; init; }

    public override string ToString() =>
        Error != null
            ? $"ERROR: {Error}"
            : $"Match: {IsMatch}  |  Cosine similarity: {CosineSimilarity:F4}  (threshold: 0.363)";
}
