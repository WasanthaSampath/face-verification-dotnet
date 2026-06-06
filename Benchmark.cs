using System.Diagnostics;
using OpenCvSharp;

public static class Benchmark
{
    public static void Run(string imagePath1, string imagePath2, int iterations = 50)
    {
        Console.WriteLine("=======================================================");
        Console.WriteLine("  Face Verification — Performance Benchmark");
        Console.WriteLine("=======================================================");
        Console.WriteLine($"  Image 1   : {imagePath1}");
        Console.WriteLine($"  Image 2   : {imagePath2}");
        Console.WriteLine($"  Iterations: {iterations}");
        Console.WriteLine();

        using Mat img1 = Cv2.ImRead(imagePath1);
        using Mat img2 = Cv2.ImRead(imagePath2);
        if (img1.Empty() || img2.Empty())
        {
            Console.WriteLine("ERROR: Could not load one or both images.");
            return;
        }
        Console.WriteLine($"  img1 size : {img1.Width}x{img1.Height}");
        Console.WriteLine($"  img2 size : {img2.Width}x{img2.Height}");
        Console.WriteLine();

        // model load time
        Console.Write("Loading models... ");
        var loadSw = Stopwatch.StartNew();
        using var verifier = new FaceVerifier();
        loadSw.Stop();
        Console.WriteLine($"{loadSw.Elapsed.TotalMilliseconds:F1} ms");
        Console.WriteLine();

        // cold run
        Console.Write("Cold run (1st inference)... ");
        var (coldResult, coldT) = verifier.VerifyTimed(img1, img2);
        Console.WriteLine($"{coldT.TotalMs:F1} ms  ->  {coldResult}");
        Console.WriteLine();

        // warm runs
        Console.WriteLine($"Running {iterations} warm iterations...");
        var totalMs      = new double[iterations];
        var resizeMs     = new double[iterations];
        var pixelCopyMs  = new double[iterations];
        var yunetInferMs = new double[iterations];
        var alignMs      = new double[iterations];
        var sfaceInferMs = new double[iterations];

        for (int i = 0; i < iterations; i++)
        {
            var (_, t) = verifier.VerifyTimed(img1, img2);
            totalMs[i]      = t.TotalMs;
            resizeMs[i]     = t.ResizeMs;
            pixelCopyMs[i]  = t.PixelCopyMs;
            yunetInferMs[i] = t.YuNetInferMs;
            alignMs[i]      = t.AlignMs;
            sfaceInferMs[i] = t.SFaceInferMs;
        }

        Console.WriteLine();
        PrintTable(totalMs, resizeMs, pixelCopyMs, yunetInferMs, alignMs, sfaceInferMs);

        double throughput = 1000.0 / Percentile(totalMs, 50);
        Console.WriteLine($"\n  Estimated throughput (p50): ~{throughput:F1} req/s (single-threaded)");
        Console.WriteLine("=======================================================");
    }

    private static void PrintTable(
        double[] total, double[] resize, double[] pixelCopy,
        double[] yunetInfer, double[] align, double[] sfaceInfer)
    {
        string hdr = $"  {"Stage",-28} {"Min",8} {"Avg",8} {"p50",8} {"p95",8} {"p99",8} {"Max",8}";
        string sep = $"  {new string('-', 28)} {new string('-', 8)} {new string('-', 8)} {new string('-', 8)} {new string('-', 8)} {new string('-', 8)} {new string('-', 8)}";

        Console.WriteLine(hdr);
        Console.WriteLine(sep);
        Console.WriteLine("  YuNet detect (x2 images):");
        PrintRow("    resize",            resize);
        PrintRow("    pixel copy",        pixelCopy);
        PrintRow("    ONNX inference",    yunetInfer);
        Console.WriteLine("  SFace embed (x2 images):");
        PrintRow("    align / warp",      align);
        PrintRow("    ONNX inference",    sfaceInfer);
        Console.WriteLine(sep);
        PrintRow("  Total (end-to-end)", total);
    }

    private static void PrintRow(string label, double[] ms)
    {
        var sorted = (double[])ms.Clone();
        Array.Sort(sorted);
        Console.WriteLine(
            $"  {label,-26} " +
            $"{sorted[0],7:F1}ms " +
            $"{sorted.Average(),7:F1}ms " +
            $"{Percentile(sorted, 50),7:F1}ms " +
            $"{Percentile(sorted, 95),7:F1}ms " +
            $"{Percentile(sorted, 99),7:F1}ms " +
            $"{sorted[^1],7:F1}ms");
    }

    private static double Percentile(double[] sorted, int p)
    {
        double idx = (p / 100.0) * (sorted.Length - 1);
        int lo = (int)idx;
        int hi = Math.Min(lo + 1, sorted.Length - 1);
        return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
    }
}
