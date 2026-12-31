package ae.voiceguard.app;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.*;
import android.util.AttributeSet;
import android.view.View;

/** From human to AI: the model's own score on its own scale, with the two lines of the exams as borders. Not a percentage, because it is none. */
public class Meter extends View {
    private static final float LOW = .42f, HIGH = .62f; private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG); private final float dp = getResources().getDisplayMetrics().density; private float at = -1; private int got = -1; private ValueAnimator a;
    public Meter(Context c, AttributeSet s) { super(c, s); }

    static float place(double s, double red) { return (float) (s <= Detector.UNSURE ? LOW * Math.max(0, (s + 12) / (Detector.UNSURE + 12)) : s <= red ? LOW + (HIGH - LOW) * (s - Detector.UNSURE) / (red - Detector.UNSURE) : HIGH + (1 - HIGH) * Math.min(1, (s - red) / (12 - red))); }

    /** Before there is a score: how many of the three pieces of voice are in. */
    void collect(int n) { if (n != got) { got = n; invalidate(); } }

    void show(double score, double red) {
        got = -1;
        float to = Double.isNaN(score) ? -1 : place(score, red); if (to < 0) { at = -1; invalidate(); return; } if (a != null) a.cancel();
        a = ValueAnimator.ofFloat(at < 0 ? .5f : at, to).setDuration(500); a.addUpdateListener(v -> { at = (float) v.getAnimatedValue(); invalidate(); }); a.start();
    }

    @Override protected void onDraw(Canvas c) {
        float w = getWidth(), y = getHeight() / 2f, t = 5 * dp, gap = 2.5f * dp, m = 12 * dp; boolean right = getLayoutDirection() == LAYOUT_DIRECTION_RTL; int[] k = {0xFF2FE0C0, 0xFFFFC24B, 0xFFFF5D73}; float[] e = {0, LOW, HIGH, 1};
        if (right) c.scale(-1, 1, w / 2, y);
        if (got >= 0) { float part = (w - 2 * m) / 3; for (int i = 0; i < 3; i++) { p.setColor(0xFF4FA8FF); p.setAlpha(i < got ? 255 : 70); c.drawRoundRect(m + i * part + (i > 0 ? gap : 0), y - t, m + (i + 1) * part - (i < 2 ? gap : 0), y + t, t, t, p); } return; } w -= 2 * m; p.setStrokeCap(Paint.Cap.BUTT); int z = at < LOW ? 0 : at < HIGH ? 1 : 2;
        for (int i = 0; i < 3; i++) { p.setColor(k[i]); p.setAlpha(at >= 0 && z == i ? 255 : 90); c.drawRoundRect(m + e[i] * w + (i > 0 ? gap : 0), y - t, m + e[i + 1] * w - (i < 2 ? gap : 0), y + t, t, t, p); }
        if (at < 0) return; float x = m + at * w; p.setColor(0x40000000); c.drawCircle(x, y + 2 * dp, 12 * dp, p); p.setColor(Color.WHITE); c.drawCircle(x, y, 11 * dp, p); p.setColor(k[z]); c.drawCircle(x, y, 6 * dp, p);
    }
}
