package ae.voiceguard.app;

import android.animation.*;
import android.graphics.*;
import android.graphics.drawable.Drawable;
import android.view.View;

/** The colours of each state: light, middle and deep of the orb, the page behind it and its glow. */
final class Look {
    static final int IDLE = 4;
    /** By the numbers in Live: human, not sure, AI, listening; then idle. */
    static final int[][] OF = {
        {0xFF8CFFE0, 0xFF2FE0C0, 0xFF1F8FD0, 0xFF04121A, 0xFF0E5A5C},
        {0xFFFFE9A8, 0xFFFFC24B, 0xFFE0702E, 0xFF150D04, 0xFF6B430C},
        {0xFFFF9A6B, 0xFFFF5D73, 0xFFC22A6B, 0xFF17060F, 0xFF7A1533},
        {0xFFA9DBFF, 0xFF4FA8FF, 0xFF5A5BE8, 0xFF070A1C, 0xFF1B2F7A},
        {0xFF35F0D0, 0xFF4FA8FF, 0xFFA07BFF, 0xFF070A1C, 0xFF1D2A70}};

    /** A page that is lit from behind the orb. */
    static final class Glow extends Drawable {
        private final Paint p = new Paint(); private final float at; private int base, light; private boolean second;
        Glow(int state, float at) { this.at = at; base = OF[state][3]; light = OF[state][4]; second = state == IDLE; }
        void to(int b, int l) { base = b; light = l; invalidateSelf(); }
        @Override public void draw(Canvas c) {
            Rect r = getBounds(); c.drawColor(base); float w = r.width();
            p.setShader(new RadialGradient(w / 2, r.height() * at, w * 1.05f, light, light & 0xFFFFFF, Shader.TileMode.CLAMP)); c.drawRect(r, p);
            if (second) { p.setShader(new RadialGradient(w * .95f, 0, w * .75f, 0xAA35227C, 0x0035227C, Shader.TileMode.CLAMP)); c.drawRect(r, p); }
        }
        @Override public void setAlpha(int a) {} @Override public void setColorFilter(ColorFilter f) {}
        @Override public int getOpacity() { return PixelFormat.OPAQUE; }
    }

    static Glow light(View v, int state, float at) { Glow g = new Glow(state, at); v.setBackground(g); return g; }
    static void fade(Glow g, int state) {
        ArgbEvaluator e = new ArgbEvaluator(); int b = g.base, l = g.light; ValueAnimator a = ValueAnimator.ofFloat(0, 1).setDuration(450);
        a.addUpdateListener(v -> g.to((int) e.evaluate(v.getAnimatedFraction(), b, OF[state][3]), (int) e.evaluate(v.getAnimatedFraction(), l, OF[state][4]))); a.start();
    }
}
