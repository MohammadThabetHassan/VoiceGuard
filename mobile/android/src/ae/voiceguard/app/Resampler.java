package ae.voiceguard.app;

import java.util.Arrays;

/** Any sample rate to 16 kHz with the filter the model's tests used (torchaudio: windowed sinc, width 6, rolloff 0.99), piece by piece so that a long file never sits in memory at its full rate. */
final class Resampler {
    private final int o, n, width; private final int[] first; private final float[][] taps;
    private float[] in, out = new float[1 << 16]; private int have, made; private long base, block, total;

    Resampler(int rate) {
        int a = rate, b = Detector.RATE; while (b != 0) { int t = a % b; a = b; b = t; }
        o = rate / a; n = Detector.RATE / a; double f = Math.min(o, n) * .99; width = (int) Math.ceil(6 * o / f); first = new int[n]; taps = new float[n][];
        for (int i = 0; i < n; i++) {
            int from = Integer.MAX_VALUE, to = 0; double[] k = new double[2 * width + o];
            for (int j = 0; j < k.length; j++) { double t = ((double) -i / n + (double) (j - width) / o) * f; if (Math.abs(t) >= 6) continue; from = Math.min(from, j); to = j; double w = Math.cos(t * Math.PI / 12); k[j] = (t == 0 ? 1 : Math.sin(t * Math.PI) / (t * Math.PI)) * w * w * f / o; }
            first[i] = from; taps[i] = new float[to - from + 1]; for (int j = 0; j < taps[i].length; j++) taps[i][j] = (float) k[from + j];
        }
        in = new float[1 << 16]; have = width; base = -width;
    }

    void push(float[] x, int len) { total += len; append(x, len); run(Long.MAX_VALUE); }
    float[] finish() { long want = (total * n + o - 1) / o; append(new float[2 * width + 2 * o], 2 * width + 2 * o); run(want); return Arrays.copyOf(out, (int) want); }

    private void append(float[] x, int len) { if (have + len > in.length) in = Arrays.copyOf(in, Math.max(in.length * 2, have + len)); System.arraycopy(x, 0, in, have, len); have += len; }

    private void run(long want) {
        while (made < want && block * o - width - base + 2 * width + o <= have) {
            int at = (int) (block * o - width - base);
            for (int i = 0; i < n; i++) { if (made == out.length) out = Arrays.copyOf(out, made * 2); float s = 0; float[] t = taps[i]; for (int j = 0, p = at + first[i]; j < t.length; j++) s += t[j] * in[p + j]; out[made++] = s; }
            block++;
        }
        int drop = (int) Math.min(have, block * o - width - base); if (drop > 0) { System.arraycopy(in, drop, in, 0, have - drop); have -= drop; base += drop; }
    }
}
