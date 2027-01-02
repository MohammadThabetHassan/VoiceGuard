package ae.voiceguard.app;

import android.animation.*;
import android.content.Context;
import android.graphics.*;
import android.os.SystemClock;
import android.util.AttributeSet;
import android.view.View;

/** The heart of the app: a glowing ball with the logo, and around it the voice itself. Every stroke of the ring is a quarter of a second: round and uneven for a human voice, square and equal for an AI voice, hollow for not sure, a dot for silence. */
public class Orb extends View {
    static final int RING = 72;
    private static final float[][] V = {{30, 33, 20}, {42, 41, 27}, {54, 53, 27}, {66, 41, 27}, {78, 33, 20}};
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG); private final Path path = new Path(); private final int[] c = Look.OF[Look.IDLE].clone();
    private int state = Look.IDLE; private String level = "", kind = ""; private boolean moving, whole; private float part = -1, beat, wanted; private long since;
    private Shader glow, ball, shine; private float lastW, lastH;

    public Orb(Context x, AttributeSet a) { super(x, a); }

    void state(int s) {
        if (s == state) return; state = s; int[] from = c.clone(); ArgbEvaluator e = new ArgbEvaluator(); ValueAnimator a = ValueAnimator.ofFloat(0, 1).setDuration(450);
        a.addUpdateListener(v -> { for (int i = 0; i < 3; i++) c[i] = (int) e.evaluate(v.getAnimatedFraction(), from[i], Look.OF[s][i]); glow = null; invalidate(); }); a.start();
    }
    /** Live: the newest quarter seconds, the latest one on top. */
    void live(Track t) { String l = t.levels(); if (l.length() != level.length()) { since = SystemClock.uptimeMillis(); wanted = l.isEmpty() ? 0 : (l.charAt(l.length() - 1) - '0') / 9f; } level = l; kind = t.kinds(); whole = false; moving = true; invalidate(); }
    /** A finished recording, once around the ball, starting on top. */
    void whole(Track t) { Track q = t.squeeze(RING); level = q.levels(); kind = q.kinds(); whole = true; moving = false; invalidate(); }
    void idle() { level = kind = ""; moving = true; invalidate(); }
    /** How much of the ring is lit: the checking so far, or the playback. Below zero: all of it. */
    void part(float x) { part = x; invalidate(); }

    @Override public void setPressed(boolean on) { super.setPressed(on); animate().scaleX(on ? .95f : 1).scaleY(on ? .95f : 1).setDuration(120).start(); }

    private static int mix(int a, int b, float t) { return Color.rgb((int) (Color.red(a) + (Color.red(b) - Color.red(a)) * t), (int) (Color.green(a) + (Color.green(b) - Color.green(a)) * t), (int) (Color.blue(a) + (Color.blue(b) - Color.blue(a)) * t)); }

    @Override protected void onDraw(Canvas k) {
        float w = getWidth(), h = getHeight(), x = w / 2, y = h / 2, r = Math.min(w, h) * .235f; boolean still = !ValueAnimator.areAnimatorsEnabled(); double t = still ? 0 : SystemClock.uptimeMillis() / 1000.;
        if (glow == null || w != lastW || h != lastH) {
            lastW = w; lastH = h; glow = new RadialGradient(x, y, r * 2.15f, new int[]{c[1] & 0xFFFFFF | 0x85000000, c[1] & 0xFFFFFF | 0x33000000, c[1] & 0xFFFFFF}, new float[]{.25f, .55f, 1}, Shader.TileMode.CLAMP);
            ball = new RadialGradient(x - r * .32f, y - r * .42f, r * 1.75f, new int[]{mix(c[0], Color.WHITE, .3f), c[1], mix(c[2], 0xFF000020, .3f)}, new float[]{0, .42f, 1}, Shader.TileMode.CLAMP); shine = new RadialGradient(x - r * .3f, y - r * .55f, r * .85f, 0x73FFFFFF, 0x00FFFFFF, Shader.TileMode.CLAMP);
        }
        beat += (wanted - beat) * .12f; float breath = (float) (1 + .018 * Math.sin(t * 1.7) + .07 * beat), ball_ = r * breath;
        p.setStyle(Paint.Style.FILL); p.setShader(glow); k.drawCircle(x, y, r * 2.15f, p); p.setShader(null);

        float slide = !whole && !level.isEmpty() && !still ? 2 * (1 - Math.min(1, (SystemClock.uptimeMillis() - since) / 500f)) : 0, r0 = r * 1.2f, room = Math.min(w, h) / 2 - r0 - 2, bar = r * .056f; int n = level.length();
        for (int i = 0; i < RING; i++) {
            char q; float len; boolean lit = part < 0 || i < part * RING; double a = i * 2 * Math.PI / RING - Math.PI / 2;
            if (n == 0) { q = Track.HUMAN; len = (float) (room * (.12 + .5 * Math.abs(Math.sin(i * .55) * Math.cos(i * .21 + 1)) * (.72 + .28 * Math.sin(t * 1.4 + i * .35)) + .1 * Math.abs(Math.sin(i * 2.3)))); if (part >= 0 && !lit) len *= .5f; }
            else { int j = whole ? (int) ((long) i * n / RING) : n - 1 - i; if (j < 0) { q = Track.QUIET; len = 0; } else { q = kind.charAt(j); len = room * (.08f + .1f * (level.charAt(j) - '0')); } if (!whole) a = -a - Math.PI + slide * 2 * Math.PI / RING; } // live runs backwards from the top
            p.setColor(mix(c[0], c[2], (float) (Math.sin(a) + 1) / 2)); int alpha = q == Track.QUIET ? 90 : q == Track.WAIT ? 130 : 255; p.setAlpha(lit ? alpha : alpha / 4);
            if (!whole && n > 0 && i > RING - 14) p.setAlpha(p.getAlpha() * (RING - i) / 14); // the oldest fade out
            if (q == Track.AI) len = room * .48f; if (q == Track.QUIET) len = 0; float cos = (float) Math.cos(a), sin = (float) Math.sin(a);
            p.setStyle(Paint.Style.STROKE); p.setStrokeCap(q == Track.AI ? Paint.Cap.BUTT : Paint.Cap.ROUND); p.setStrokeWidth(q == Track.AI ? bar * 1.45f : bar);
            if (q == Track.UNSURE) { p.setStrokeWidth(bar * .4f); path.rewind(); path.addRoundRect(r0, -bar * .6f, r0 + Math.max(len, bar * 1.4f), bar * .6f, bar * .6f, bar * .6f, Path.Direction.CW); k.save(); k.translate(x, y); k.rotate((float) Math.toDegrees(a)); k.drawPath(path, p); k.restore(); }
            else k.drawLine(x + r0 * cos, y + r0 * sin, x + (r0 + len + .1f) * cos, y + (r0 + len + .1f) * sin, p);
        }

        p.setStyle(Paint.Style.FILL); p.setAlpha(255); p.setShader(ball); k.drawCircle(x, y, ball_, p); p.setShader(shine); k.drawCircle(x, y, ball_, p); p.setShader(null);
        p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(r * .018f); p.setColor(0x55FFFFFF); k.drawCircle(x, y, ball_ - r * .01f, p);
        p.setColor(Color.WHITE); p.setStrokeCap(Paint.Cap.ROUND); float z = r * .0135f * breath; p.setStrokeWidth(8.6f * z);
        for (int i = 0; i < 5; i++) { float move = !whole && n > 0 ? (float) (beat * 9 * Math.sin(t * 9 + i * 1.3)) : 0; k.drawLine(x + (V[i][0] - 54) * z, y + (V[i][1] - 56 - move) * z, x + (V[i][0] - 54) * z, y + (V[i][1] + V[i][2] - 56 + move) * z, p); }
        if (moving && !still && isShown()) postInvalidateOnAnimation();
    }
}
