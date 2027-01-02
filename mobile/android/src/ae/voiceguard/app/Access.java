package ae.voiceguard.app;

import android.accessibilityservice.AccessibilityService;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.media.AudioManager;
import android.os.*;
import android.text.SpannableStringBuilder;
import android.text.style.*;
import android.view.*;
import android.view.accessibility.AccessibilityEvent;
import android.widget.TextView;

/** The call switch. It reads nothing from the screen. While it is on, Android lets VoiceGuard hear a call on speaker, and it can notice that a call began and show the badge over the call app. */
public class Access extends AccessibilityService {
    private static volatile Access me;
    static volatile Runnable changed; // the front page wants to know when the switch moves
    static boolean on() { return me != null; }
    private static void tell() { Runnable r = changed; if (r != null) r.run(); }
    /** Listening has begun: show the badge until it ends. */
    static void watch() { Access a = me; if (a != null) a.h.post(a.tick); }

    /** Opens the live page over a dark screen. Only this service may do that from the background. */
    static void light() { Access a = me; if (a != null) a.h.post(() -> a.startActivity(new Intent(a, LiveScreen.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))); }

    private final Handler h = new Handler(Looper.getMainLooper());
    private final AudioManager.OnModeChangedListener calls = this::mode;
    private boolean inCall; private TextView badge; private WindowManager.LayoutParams place; private int shown = -1;

    private final Runnable tick = new Runnable() {
        @Override public void run() { h.removeCallbacks(this); Guard.State s = Guard.now; if (s == null || me == null) { hide(); return; } if (LiveScreen.visible) hide(); else show(s); h.postDelayed(this, 300); }
    };

    @Override protected void onServiceConnected() { me = this; AudioManager am = getSystemService(AudioManager.class); am.addOnModeChangedListener(getMainExecutor(), calls); mode(am.getMode()); watch(); tell(); }
    @Override public boolean onUnbind(Intent i) { me = null; getSystemService(AudioManager.class).removeOnModeChangedListener(calls); h.removeCallbacksAndMessages(null); hide(); tell(); return false; }
    @Override public void onAccessibilityEvent(AccessibilityEvent e) {}
    @Override public void onInterrupt() {}

    private void mode(int m) {
        boolean call = m == AudioManager.MODE_IN_CALL || m == AudioManager.MODE_IN_COMMUNICATION;
        if (call && !inCall && Guard.now == null && Prefs.auto(this) && !Guard.start(this)) Guard.offer(this);
        inCall = call;
    }

    private void show(Guard.State s) {
        WindowManager w = getSystemService(WindowManager.class); float dp = getResources().getDisplayMetrics().density;
        if (badge == null) {
            badge = new TextView(this); badge.setTextColor(Color.WHITE); badge.setTextSize(16); int a = (int) (18 * dp), b = (int) (12 * dp); badge.setPadding(a, b, a, b); badge.setMaxWidth((int) (300 * dp)); badge.setElevation(6 * dp);
            place = new WindowManager.LayoutParams(-2, -2, WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY, WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE | WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN, PixelFormat.TRANSLUCENT);
            place.gravity = Gravity.TOP | Gravity.CENTER_HORIZONTAL; place.y = (int) (96 * dp); badge.setOnTouchListener(new Drag()); badge.setOnClickListener(v -> startActivity(new Intent(this, LiveScreen.class).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)));
            w.addView(badge, place); shown = -1;
        }
        int key = s.verdict * 8 + (s.speakerOff ? 1 : 0) + (s.blocked ? 2 : 0) + (s.faint() ? 4 : 0); if (key == shown) return; shown = key; Context t = Prefs.wrap(this);
        int l = LiveScreen.look(s); boolean ai = l == Live.AI; int[] c = Look.OF[l]; GradientDrawable g = ai ? new GradientDrawable(GradientDrawable.Orientation.TL_BR, new int[]{0xFFFF5D73, 0xFFB01E50}) : new GradientDrawable(); if (!ai) { g.setColor(0xF20E1538); g.setStroke((int) (1.5f * dp), c[1]); } g.setCornerRadius(24 * dp); badge.setBackground(g);
        String word = s.speakerOff && !ai ? t.getString(R.string.speaker_off) : t.getString(s.faint() ? R.string.faint : LiveScreen.word(l)); SpannableStringBuilder x = new SpannableStringBuilder(ai ? word : "\u25CF  " + word); x.setSpan(new StyleSpan(Typeface.BOLD), 0, x.length(), 0); if (!ai) x.setSpan(new ForegroundColorSpan(c[1]), 0, 1, 0);
        if (ai) { x.setSpan(new RelativeSizeSpan(1.3f), 0, word.length(), 0); x.append("\n" + t.getString(R.string.d_ai)); } badge.setText(x); badge.announceForAccessibility(x);
    }
    private void hide() { if (badge != null) getSystemService(WindowManager.class).removeView(badge); badge = null; }

    /** The badge can be pushed out of the way; a short touch opens the app. */
    private final class Drag implements View.OnTouchListener {
        private float x, y; private int px, py; private boolean moved;
        @Override public boolean onTouch(View v, MotionEvent e) {
            switch (e.getActionMasked()) {
                case MotionEvent.ACTION_DOWN: x = e.getRawX(); y = e.getRawY(); px = place.x; py = place.y; moved = false; return true;
                case MotionEvent.ACTION_MOVE:
                    if (!moved && Math.hypot(e.getRawX() - x, e.getRawY() - y) < ViewConfiguration.get(Access.this).getScaledTouchSlop()) return true;
                    moved = true; place.x = px + (int) (e.getRawX() - x); place.y = Math.max(0, py + (int) (e.getRawY() - y)); getSystemService(WindowManager.class).updateViewLayout(v, place); return true;
                case MotionEvent.ACTION_UP: if (!moved) v.performClick(); return true;
                default: return true;
            }
        }
    }
}
