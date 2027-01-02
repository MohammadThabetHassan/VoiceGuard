package ae.voiceguard.app;

import android.content.Context;
import android.graphics.*;
import android.util.AttributeSet;
import android.view.View;

/** The voice strip: round uneven strokes for a human voice, square equal blocks for an AI voice, hollow ones for "not sure", dots for silence. Readable without colour. */
public class Ribbon extends View {
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF r = new RectF();
    private final float dp = getResources().getDisplayMetrics().density;
    private String level = "", kind = "";
    private boolean white, fit;
    private float played = -1;

    public Ribbon(Context c) { super(c); }
    public Ribbon(Context c, AttributeSet a) { super(c, a); }

    /** white: on a coloured screen. fit: the whole recording across the width; otherwise the newest bars. */
    void show(Track t, boolean white, boolean fit) { level = t.levels(); kind = t.kinds(); this.white = white; this.fit = fit; invalidate(); }
    void played(float part) { played = part; invalidate(); }

    @Override protected void onDraw(Canvas c) {
        int n = level.length(); if (n == 0) return;
        float w = getWidth(), h = getHeight(), step = fit ? w / n : 8 * dp, bar = Math.min(step * .62f, 9 * dp); int most = (int) (w / step), from = Math.max(0, n - most); boolean right = getLayoutDirection() == LAYOUT_DIRECTION_RTL;
        for (int i = from; i < n; i++) {
            float x = (i - from + .5f) * step; if (right) x = w - x;
            char k = kind.charAt(i); int l = level.charAt(i) - '0';
            p.setColor(white ? Color.WHITE : getContext().getColor(k == Track.AI ? R.color.ai : k == Track.UNSURE ? R.color.unsure : k == Track.HUMAN ? R.color.human : R.color.muted));
            p.setAlpha(k == Track.WAIT ? 110 : k == Track.QUIET ? 90 : played >= 0 && i + 1 > played * n ? 110 : 255); p.setStyle(Paint.Style.FILL);
            float half = k == Track.AI ? h * .30f : k == Track.QUIET ? bar / 2 : Math.max(bar / 2, h * (.06f + .044f * l));
            r.set(x - bar / 2, h / 2 - half, x + bar / 2, h / 2 + half);
            if (k == Track.AI) c.drawRect(r, p);
            else { if (k == Track.UNSURE) { p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(1.6f * dp); r.inset(.8f * dp, .8f * dp); } c.drawRoundRect(r, bar / 2, bar / 2, p); }
        }
    }
}
