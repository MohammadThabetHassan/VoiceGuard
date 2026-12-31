package ae.voiceguard.app;

import java.util.*;

/** The rule for a live call, see RULE.md. Feed it half seconds of sound; it says when a piece is worth scoring and what the scores mean together. */
final class Live {
    static final int HUMAN = 0, UNSURE = 1, AI = 2, LISTENING = 3; // LISTENING: not enough voice yet
    /** The red line of a call, stricter than that of a file: 99.5% of the real development clips stay below it instead of 98%, because a call is judged again every 2 seconds. Between the lines it is "not sure". See RULE.md. */
    static final double WARN = 2.706;
    private static final int FRAME = 320, NEED = 75, KEEP = 6, LEAST = 3;
    private static final double ABOVE_ROOM = 9, QUIET = -62;

    private final float[] last = new float[Detector.PIECE];
    private final ArrayDeque<Double> room = new ArrayDeque<>(); // loudness of the frames of the last 30 seconds
    private final ArrayDeque<Double> scores = new ArrayDeque<>();
    private double all, mean = Double.NaN, worst = Double.NaN; private int count;
    private long heard, next = Detector.PIECE;
    private int verdict = LISTENING, inARow;
    private boolean warned, idle;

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
        next = heard + Detector.HOP; idle = voice() < NEED;
        return idle ? null : last.clone();
    }

    /** True when a piece was due but nobody was talking. */
    boolean idle() { return idle; }

    /** How many of the last 200 frames hold a voice. */
    int voice() {
        double[] r = room.stream().mapToDouble(d -> d).sorted().toArray();
        double line = Math.max(QUIET, r[r.length / 10] + ABOVE_ROOM); int n = 0, skip = room.size() - 200;
        for (double d : room) if (skip-- <= 0 && d > line) n++;
        return n;
    }

    /** Adds the score of a piece. True exactly once: when the user must be warned. */
    boolean add(double score) {
        all += score; count++; scores.addLast(score); if (scores.size() > KEEP) scores.removeFirst();
        if (scores.size() < LEAST) return false;
        double sum = 0; int over = 0;
        for (double s : scores) { sum += s; if (s > WARN) over++; }
        mean = sum / scores.size();
        verdict = mean > WARN && over * 3 >= scores.size() * 2 ? AI : mean > Detector.UNSURE ? UNSURE : HUMAN;
        if (warned) worst = Math.max(worst, mean);
        inARow = verdict == AI ? inARow + 1 : 0;
        if (inARow < 2 || warned) return false;
        worst = mean; return warned = true;
    }

    /** What to show: a warning stays. */
    int verdict() { return warned ? AI : verdict == AI ? UNSURE : verdict; }
    /** Where the needle stands: the last pieces, and after a warning the worst moment. */
    double score() { return warned ? worst : mean; }
    double overallScore() { return warned ? worst : count < LEAST ? Double.NaN : all / count; }
    /** The answer for the whole call when it is over. */
    int overall() { return warned ? AI : count < LEAST ? LISTENING : all / count > Detector.UNSURE ? UNSURE : HUMAN; }
}
