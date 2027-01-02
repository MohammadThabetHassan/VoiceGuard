package ae.voiceguard.app;

import java.util.*;

/** The rule for a live call, see RULE.md. Feed it half seconds of sound; it says when a piece is worth scoring and what the scores mean together. */
final class Live {
    static final int HUMAN = 0, UNSURE = 1, AI = 2, LISTENING = 3; // LISTENING: not enough voice yet
    /** The red line of a call, stricter than that of a file: 99.5% of the real development clips stay below it instead of 98%, because a call is judged again every 2 seconds. Between the lines it is "not sure". See RULE.md. */
    static final double WARN = 2.706;
    private static final int FRAME = 320, NEED = 75, KEEP = 6, LEAST = 3;
    private static final double ABOVE_ROOM = 9, QUIET = -62;
    /** A faint piece (less voice, or a quieter one) may raise the warning, with MORE proof, but never decides what the screen says: a noisy room would fill it with "not sure". */
    private static final double FAINT_ABOVE = 7, MORE = 1.5; private static final int FAINT_NEED = 50;

    private final float[] last = new float[Detector.PIECE];
    private final ArrayDeque<Double> room = new ArrayDeque<>(); // loudness of the frames of the last 30 seconds
    private final ArrayDeque<Double> scores = new ArrayDeque<>(); // clear pieces
    private final ArrayDeque<double[]> recent = new ArrayDeque<>(); // clear and faint ones: score, extra proof
    private double all, mean = Double.NaN, worst = Double.NaN; private int count;
    private long heard, next = Detector.PIECE;
    private int verdict = LISTENING, clearRow, allRow; // how often in a row the clear pieces alone, or all of them, sounded AI-made
    private boolean warned, idle, clear = true;

    static double db(float[] x, int from, int n) {
        double m = 0, s = 0;
        for (int i = from; i < from + n; i++) m += x[i];
        m /= n;
        for (int i = from; i < from + n; i++) s += (x[i] - m) * (x[i] - m);
        return s == 0 ? -120 : Math.max(-120, 10 * Math.log10(s / n));
    }

    /** Takes whole frames of 20 ms. Returns the piece to score now, or null: too early, or nobody is talking. */
    float[] hear(float[] x) {
        if (x.length % FRAME != 0 || x.length > last.length) throw new IllegalArgumentException("whole frames only");
        System.arraycopy(last, x.length, last, 0, last.length - x.length);
        System.arraycopy(x, 0, last, last.length - x.length, x.length);
        for (int i = 0; i < x.length; i += FRAME) { room.addLast(db(x, i, FRAME)); if (room.size() > 1500) room.removeFirst(); }
        heard += x.length;
        idle = false; if (heard < next) return null;
        next = heard + Detector.HOP; clear = voice(ABOVE_ROOM) >= NEED; idle = !clear && voice(FAINT_ABOVE) < FAINT_NEED;
        return idle ? null : last.clone();
    }

    /** True when a piece was due but nobody was talking. */
    boolean idle() { return idle; }

    /** False when the piece to score was a faint one. */
    boolean clear() { return clear; }
    /** How many clear pieces were scored. */
    int count() { return count; }

    /** How many of the last 200 frames hold a voice, this far above the room. */
    private int voice(double above) {
        double[] r = room.stream().mapToDouble(d -> d).sorted().toArray();
        double line = Math.max(QUIET, r[r.length / 10] + above); int n = 0, skip = room.size() - 200;
        for (double d : room) if (skip-- <= 0 && d > line) n++;
        return n;
    }

    /** Adds the score of the piece that hear() gave last. True exactly once: when the user must be warned. */
    boolean add(double score) {
        if (clear) {
            all += score; count++; scores.addLast(score); if (scores.size() > KEEP) scores.removeFirst();
            if (scores.size() >= LEAST) { mean = scores.stream().mapToDouble(d -> d).average().getAsDouble(); verdict = mean > Detector.UNSURE ? UNSURE : HUMAN; clearRow = mean > WARN && scores.stream().filter(d -> d > WARN).count() * 3 >= scores.size() * 2 ? clearRow + 1 : 0; }
        }
        recent.addLast(new double[]{score, clear ? 0 : MORE}); if (recent.size() > KEEP) recent.removeFirst();
        if (recent.size() < LEAST) return false;
        double sum = 0, more = 0; int over = 0;
        for (double[] s : recent) { sum += s[0]; more = Math.max(more, s[1]); if (s[0] > WARN) over++; }
        double now = sum / recent.size(); if (clear && mean > now) now = mean;
        if (warned) worst = Math.max(worst, now);
        allRow = sum / recent.size() > WARN + more && over * 3 >= recent.size() * 2 ? allRow + 1 : 0;
        if (Math.max(clearRow, allRow) < 2 || warned) return false; // the clear pieces alone are enough: a faint one must never cost a warning
        worst = now; return warned = true;
    }

    /** What to show: a warning stays. */
    int verdict() { return warned ? AI : verdict; }
    /** Where the needle stands: the last pieces, and after a warning the worst moment. */
    double score() { return warned ? worst : mean; }
    double overallScore() { return warned ? worst : count < LEAST ? Double.NaN : all / count; }
    /** The answer for the whole call when it is over. */
    int overall() { return warned ? AI : count < LEAST ? LISTENING : all / count > Detector.UNSURE ? UNSURE : HUMAN; }
}
