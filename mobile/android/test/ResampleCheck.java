package ae.voiceguard.app;
import java.nio.*; import java.nio.file.*;
/** ResampleCheck RATE IN.f32 WANT.f32 : the converter against torchaudio, fed in uneven chunks as a decoder does. */
public class ResampleCheck {
    static float[] rd(String p) throws Exception { FloatBuffer f = ByteBuffer.wrap(Files.readAllBytes(Paths.get(p))).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer(); float[] x = new float[f.remaining()]; f.get(x); return x; }
    public static void main(String[] a) throws Exception {
        float[] x = rd(a[1]), w = rd(a[2]); Resampler r = new Resampler(Integer.parseInt(a[0])); for (int i = 0, n; i < x.length; i += n) { n = Math.min(x.length - i, 700 + i % 1234); r.push(java.util.Arrays.copyOfRange(x, i, i + n), n); }
        float[] y = r.finish(); if (y.length != w.length) throw new AssertionError(y.length + " instead of " + w.length); double m = 0; for (int i = 0; i < y.length; i++) m = Math.max(m, Math.abs(y[i] - w[i])); System.out.printf("%s Hz: %d samples, largest difference %.7f%n", a[0], y.length, m); if (m > 1e-4) throw new AssertionError();
    }
}
