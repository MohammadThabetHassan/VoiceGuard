package ae.voiceguard.app;
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
/** Runs on the phone without the app: Bench MODEL CLIP_FOLDER prints one score per clip and the time per piece. */
public class Bench {
    static float[] read(Path p) throws IOException { ShortBuffer s = ByteBuffer.wrap(Files.readAllBytes(p)).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer(); float[] x = new float[s.remaining()]; for (int i = 0; i < x.length; i++) x[i] = s.get(i) / 32768f; return x; }
    public static void main(String[] a) throws Exception {
        long t = System.nanoTime(); Detector d; try (FileChannel c = FileChannel.open(Paths.get(a[0]))) { d = new Detector(c.map(FileChannel.MapMode.READ_ONLY, 0, c.size())); }
        System.out.printf("loaded in %.2f s%n", (System.nanoTime() - t) / 1e9); int n = 0; t = System.nanoTime();
        File[] f = new File(a[1]).listFiles(); java.util.Arrays.sort(f);
        for (File p : f) { float[] x = read(p.toPath()); double s = 0; int[] k = Detector.starts(x.length); for (int i : k) { s += d.score(Detector.cut(x, i)); n++; } System.out.printf("%s %.5f%n", p.getName(), s / k.length); }
        System.out.printf("%.3f s per piece, %d pieces%n", (System.nanoTime() - t) / 1e9 / n, n); System.exit(0);
    }
}
