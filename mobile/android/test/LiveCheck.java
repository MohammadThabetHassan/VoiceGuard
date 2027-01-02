package ae.voiceguard.app;
import java.nio.channels.FileChannel;
import java.nio.file.*;
/** LiveCheck: the rule by itself on the laptop. LiveCheck MODEL FILE..: the rule and the model on long streams, on the phone; every file is one stream. */
public class LiveCheck {
    static void ok(boolean b, String s) { if (!b) throw new AssertionError(s); }
    static float[] tone(double amp, int n) { float[] x = new float[n]; for (int i = 0; i < n; i++) x[i] = (float) (amp * Math.sin(i * .2) * (i / 1600 % 4 == 3 ? .001 : 1)); return x; }
    public static void main(String[] a) throws Exception {
        if (a.length == 0) {
            Live l = new Live(); for (int i = 0; i < 40; i++) ok(l.hear(tone(1e-4, 8000)) == null, "silence must not count");
            int n = 0; for (int i = 0; i < 40; i++) if (l.hear(tone(.02, 8000)) != null) n++; ok(n >= 9 && n <= 10, "voice every 2 s, got " + n);
            l = new Live(); ok(!l.add(5) && !l.add(5) && l.verdict() == Live.LISTENING, "three pieces first"); ok(!l.add(5) && l.verdict() == Live.UNSURE, "one AI verdict is no warning"); ok(l.add(5) && l.verdict() == Live.AI, "the second is"); ok(!l.add(5), "warn once");
            for (int i = 0; i < 9; i++) ok(!l.add(-9), "no second warning"); ok(l.verdict() == Live.AI && l.score() == 5, "a warning stays"); ok(l.overall() == Live.AI, "also at the end"); l = new Live(); ok(l.overall() == Live.LISTENING, "nothing heard is no answer"); for (int i = 0; i < 9; i++) l.add(-9); ok(l.overall() == Live.HUMAN, "human call");
            l = new Live(); for (int i = 0; i < 20; i++) ok(!l.add(i % 3 == 0 ? 5 : -9), "one loud piece in three is no AI"); l = new Live(); for (int i = 0; i < 9; i++) ok(!l.add(i % 2 == 0 ? 9 : -5), "half is not enough");
            l = new Live(); for (int i = 0; i < 9; i++) l.add(-9); int k = 0; while (!l.add(8)) k++; ok(k <= 5, "an AI voice after a human one is found, took " + k); l = new Live(); for (int i = 0; i < 20; i++) ok(!l.add(1.2), "between the lines there is no warning"); ok(l.verdict() == Live.UNSURE && l.overall() == Live.UNSURE, "but not sure");
            ok(java.util.Arrays.equals(Detector.starts(64000), new int[]{0}) && java.util.Arrays.equals(Detector.starts(100000), new int[]{0, 32000, 36000}) && Detector.starts(16000 * 600).length == 30 && Detector.starts(16000 * 600)[29] == 16000 * 600 - 64000, "pieces");
            l = new Live(); float[] low = tone(5e-4, 8000), soft = tone(1.5e-3, 8000); int faint = 0; for (int i = 0; i < 60; i++) { float[] p = l.hear(i % 8 < 3 ? soft : low); if (p != null && !l.clear()) { faint++; ok(!l.add(3.5), "faint pieces need more proof"); } } ok(faint > 9, "faint pieces are scored, got " + faint); ok(l.verdict() == Live.LISTENING && l.overall() == Live.LISTENING && l.count() == 0, "but they do not decide what the screen says");
            Live c = new Live(); boolean loud = false; for (int i = 0; i < 24; i++) if (c.hear(i % 4 == 0 && i > 8 ? soft : tone(.02, 8000)) != null) loud |= c.add(3.5); ok(loud, "clear pieces over the line still warn");
            boolean w = false; for (int i = 0; i < 30; i++) if (l.hear(i % 8 < 3 ? soft : low) != null) w |= l.add(5); ok(w && l.verdict() == Live.AI, "a sure faint AI voice warns");
            Track t = new Track(); for (int i = 0; i < 100; i++) t.add(i == 50 ? -20 : -70); t.mark(40, Track.HUMAN); t.set(70, Track.AI); Track q = t.squeeze(10); ok(q.size() == 10 && q.levels().charAt(5) == '9' && q.kinds().equals("......hahh"), "strip " + q.levels() + q.kinds());
            System.out.println("rule check ok"); return;
        }
        Detector d; try (FileChannel c = FileChannel.open(Paths.get(a[0]))) { d = new Detector(c.map(FileChannel.MapMode.READ_ONLY, 0, c.size())); }
        for (int f = 1; f < a.length; f++) {
            float[] x = Bench.read(Paths.get(a[f])); Live l = new Live(); int pieces = 0, over = 0; double at = -1;
            for (int i = 0; i + 8000 <= x.length; i += 8000) { float[] p = l.hear(java.util.Arrays.copyOfRange(x, i, i + 8000)); if (p == null) continue; double s = d.score(p); pieces++; if (s > Live.WARN) over++; if (l.add(s)) at = (i + 8000) / 16000.; }
            System.out.printf("%s %.0f %d %d %.1f%n", Paths.get(a[f]).getFileName(), x.length / 16000., pieces, over, at);
        }
        System.exit(0);
    }
}
