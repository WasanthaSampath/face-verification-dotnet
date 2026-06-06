# Face Verification POC (.NET)

A proof-of-concept 1-to-1 face verification system built with .NET 10, ONNX Runtime, and OpenCvSharp. Given two photos, it tells you whether they contain the same person.

## Models

Two ONNX models are used (place them next to the `.csproj` or in the output directory):

| Model file | Purpose | Input | Output |
| --- | --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | Face detection + 5-point landmarks | `[1, 3, 640, 640]` | Multi-scale cls/obj/kps |
| `face_recognition_sface_2021dec.onnx` | Face embedding | `[1, 3, 112, 112]` | 128-d vector |

Download from Hugging Face:
- https://huggingface.co/opencv/face_detection_yunet
- https://huggingface.co/opencv/face_recognition_sface

## Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Verify(image1, image2)                       │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
     GetEmbedding(image1)        GetEmbedding(image2)
              │                           │
              │   ┌───────────────────────┘
              ▼   ▼
    ┌─────────────────────────────────────────────────────┐
    │               GetEmbedding(image)                   │
    │                                                     │
    │  1. RESIZE image → 640×640                          │
    │           │                                         │
    │           ▼                                         │
    │  ┌─────────────────────────────────┐                │
    │  │  YuNet  (face_detection_yunet)  │                │
    │  │  Input : [1, 3, 640, 640]       │                │
    │  │  Output: cls_8/16/32  [1,N,1]   │                │
    │  │          obj_8/16/32  [1,N,1]   │                │
    │  │          kps_8/16/32  [1,N,10]  │                │
    │  └───────────────┬─────────────────┘                │
    │                  │                                  │
    │  2. DECODE best anchor across 3 strides             │
    │     score = sigmoid(cls) × sigmoid(obj)             │
    │     landmarks = (kps_offset + grid_xy) × stride     │
    │     scale back to original image size               │
    │                  │                                  │
    │                  ▼  5 landmarks (x,y) ×5            │
    │  ┌───────────────────────────────────────────────┐  │
    │  │  AlignFace                                    │  │
    │  │  EstimateAffinePartial2D(detected → reference)│  │
    │  │  WarpAffine → 112×112 crop                    │  │
    │  └───────────────┬───────────────────────────────┘  │
    │                  │                                  │
    │                  ▼                                  │
    │  ┌─────────────────────────────────┐               │
    │  │  SFace  (face_recognition_sface)│               │
    │  │  Input : [1, 3, 112, 112]       │               │
    │  │  Output: 128-d embedding        │               │
    │  └───────────────┬─────────────────┘               │
    │                  │                                  │
    │  3. L2-NORMALIZE embedding                          │
    │                  │                                  │
    └──────────────────┼──────────────────────────────────┘
                       │
              emb1     │     emb2
         ┌─────────────┴─────────────┐
         ▼                           ▼
    ┌─────────────────────────────────────────┐
    │  CosineSimilarity = dot(emb1, emb2)     │
    │  (both are unit vectors after L2-norm)  │
    └─────────────────────┬───────────────────┘
                          │
                          ▼
              similarity ≥ 0.363 ?
                 /              \
               YES               NO
                │                 │
          Match: True       Match: False
```

## Requirements

- [.NET 10 SDK](https://dotnet.microsoft.com/download)
- No GPU required — runs on CPU via ONNX Runtime

NuGet packages (restored automatically by `dotnet run`):

| Package | Version |
| --- | --- |
| `Microsoft.ML.OnnxRuntime` | 1.18.0 |
| `OpenCvSharp4` | 4.10.0 |
| `OpenCvSharp4.official.runtime.linux-x64` | 4.13.0 (Linux) |
| `OpenCvSharp4.runtime.win` | 4.10.0 (Windows) |

## How to Run

### Quick test with the bundled sample images

```bash
dotnet run
```

This runs two comparisons using the test images already in the project:

```
Comparing: test_same_person_1.jpeg  ↔  test_same_person_2.jpeg
Match: True  |  Cosine similarity: 0.6245  (threshold: 0.363)

Comparing: test_different_1.jpeg  ↔  test_different_2.jpg
Match: False  |  Cosine similarity: -0.0038  (threshold: 0.363)
```

### Compare your own images

```bash
dotnet run -- photo1.jpg photo2.jpg
```

### Use `FaceVerifier` in your own code

```csharp
using var verifier = new FaceVerifier(
    sfaceModelPath: "face_recognition_sface_2021dec.onnx",
    yunetModelPath: "face_detection_yunet_2023mar.onnx");

var result = verifier.Verify("person_a.jpg", "person_b.jpg");
Console.WriteLine(result);
// Match: True  |  Cosine similarity: 0.6245  (threshold: 0.363)
```

`FaceVerifier` also accepts `Mat` objects directly if you are already working with OpenCvSharp:

```csharp
using Mat img1 = Cv2.ImRead("person_a.jpg");
using Mat img2 = Cv2.ImRead("person_b.jpg");
var result = verifier.Verify(img1, img2);
```

## Performance

Benchmarked on CPU (single-threaded), 50 warm iterations, using two 1920×1080 JPEG inputs.

### Stage breakdown (p50)

| Stage | p50 |
| --- | --- |
| YuNet resize 1920→640 | 2.8 ms |
| YuNet pixel copy (HWC→CHW) | 4.8 ms |
| YuNet ONNX inference | 10.8 ms |
| AlignFace / warp | 0.8 ms |
| SFace ONNX inference | 35.1 ms |
| **Total per request** | **63.7 ms** |

### Summary

| Metric | Value |
| --- | --- |
| Model load (startup) | ~155 ms (one-time) |
| Cold run (1st request) | ~125 ms |
| Warm p50 | ~64 ms |
| Warm p95 | ~79 ms |
| Throughput (single-threaded) | ~17 req/s |

### REST API notes

- **Load `FaceVerifier` once at startup** and register it as a singleton — model loading takes ~155 ms and must not happen per request.
- **ONNX Runtime sessions are thread-safe** — `InferenceSession.Run()` can be called concurrently, so throughput scales roughly linearly with thread count.
- **Do one warmup call at startup** to avoid the cold-run penalty (~125 ms) hitting the first real user request.
- The pixel copy (HWC byte → CHW float) uses OpenCV's `ConvertTo` + `Split` + `Buffer.MemoryCopy` — all vectorised C++ — keeping it under 5 ms even for 640×640 inputs.

### Run the benchmark yourself

```bash
dotnet run -- --benchmark                          # 50 iterations, default images
dotnet run -- --benchmark 100                      # 100 iterations
dotnet run -- --benchmark photo1.jpg photo2.jpg 100
```

## Threshold

The default cosine similarity threshold is **0.363**, taken from the SFace paper. Adjust `CosineSimilarityThreshold` in `FaceVerification.cs` to trade off false accepts vs. false rejects:

| Threshold | Behaviour |
| --- | --- |
| 0.363 (default) | Balanced — from the SFace paper |
| ~0.45 | Stricter — fewer false accepts |
| ~0.28 | More lenient — fewer false rejects |

## Project Structure

```
face_verification_dotnet/
├── FaceVerification.cs              # FaceVerifier class (detection + alignment + embedding)
├── Program.cs                       # Entry point / demo runner
├── FaceVerificationPoc.csproj       # Project file
├── face_detection_yunet_2023mar.onnx
├── face_recognition_sface_2021dec.onnx
├── test_same_person_1.jpeg
├── test_same_person_2.jpeg
├── test_different_1.jpeg
└── test_different_2.jpg
```