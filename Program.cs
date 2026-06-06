// Usage:
//   dotnet run                                  – run built-in demo
//   dotnet run -- photo1.jpg photo2.jpg         – compare two images
//   dotnet run -- --benchmark                   – benchmark with default images (50 iterations)
//   dotnet run -- --benchmark 100               – benchmark with 100 iterations
//   dotnet run -- --benchmark photo1.jpg photo2.jpg 100

if (args.Length >= 1 && args[0] == "--benchmark")
{
    string img1  = args.Length >= 3 ? args[1] : "test_same_person_1.jpeg";
    string img2  = args.Length >= 3 ? args[2] : "test_same_person_2.jpeg";
    int    iters = int.TryParse(args[^1], out int n) && args.Length != 1 ? n : 50;
    Benchmark.Run(img1, img2, iters);
}
else if (args.Length == 2)
{
    RunVerification(args[0], args[1]);
}
else
{
    RunVerification("test_same_person_1.jpeg", "test_same_person_2.jpeg");
    RunVerification("test_different_1.jpeg",   "test_different_2.jpg");
}

static void RunVerification(string path1, string path2)
{
    Console.WriteLine($"\nComparing: {path1}  ↔  {path2}");

    using var verifier = new FaceVerifier(
        sfaceModelPath: "face_recognition_sface_2021dec.onnx",
        yunetModelPath: "face_detection_yunet_2023mar.onnx");

    var result = verifier.Verify(path1, path2);
    Console.WriteLine(result);
}
