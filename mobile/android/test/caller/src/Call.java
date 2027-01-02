package ae.voiceguard.caller;

import android.app.Activity;
import android.content.Context;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.media.*;
import android.os.*;
import android.util.Log;
import android.view.*;
import android.widget.*;

/** A staged call for tests and for the demo video: takes the phone's call state as a call app does, on speaker, and the other person is a list of clips packed into this app. No microphone, no internet, no real call. */
public class Call extends Activity {
    private volatile boolean on = true; private TextView time; private final Handler h = new Handler(Looper.getMainLooper()); private long began;
    private int dp(float v) { return (int) (v * getResources().getDisplayMetrics().density); }
    private TextView text(String s, float size, int colour, boolean bold) { TextView t = new TextView(this); t.setText(s); t.setTextSize(size); t.setTextColor(colour); t.setGravity(Gravity.CENTER); if (bold) t.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL)); return t; }

    /** A round button with a drawn sign: 0 mute, 1 loudspeaker (on), 2 keypad, 3 hang up. */
    private final class Knob extends View {
        final int k; final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG); Knob(Context c, int k) { super(c); this.k = k; }
        @Override protected void onDraw(Canvas c) {
            float w = getWidth(), r = w / 2, u = w / 64; boolean lit = k == 1; p.setStyle(Paint.Style.FILL); p.setColor(k == 3 ? 0xFFE5484D : lit ? 0xFFFFFFFF : 0x2BFFFFFF); c.drawCircle(r, r, r, p); p.setColor(lit ? 0xFF1A2238 : Color.WHITE); p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(3 * u); p.setStrokeCap(Paint.Cap.ROUND); p.setStrokeJoin(Paint.Join.ROUND); Path q = new Path();
            if (k == 0) { c.drawRoundRect(27 * u, 18 * u, 37 * u, 35 * u, 5 * u, 5 * u, p); c.drawArc(21 * u, 22 * u, 43 * u, 42 * u, 0, 180, false, p); c.drawLine(32 * u, 42 * u, 32 * u, 47 * u, p); c.drawLine(19 * u, 18 * u, 45 * u, 46 * u, p); }
            if (k == 1) { q.moveTo(18 * u, 27 * u); q.lineTo(24 * u, 27 * u); q.lineTo(32 * u, 20 * u); q.lineTo(32 * u, 44 * u); q.lineTo(24 * u, 37 * u); q.lineTo(18 * u, 37 * u); q.close(); c.drawPath(q, p); c.drawArc(29 * u, 25 * u, 41 * u, 39 * u, -60, 120, false, p); c.drawArc(27 * u, 19 * u, 48 * u, 45 * u, -55, 110, false, p); }
            if (k == 2) { p.setStyle(Paint.Style.FILL); for (int i = 0; i < 9; i++) c.drawCircle((22 + i % 3 * 10) * u, (22 + i / 3 * 10) * u, 2.6f * u, p); }
            if (k == 3) { p.setStrokeWidth(7 * u); q.moveTo(19 * u, 37 * u); q.quadTo(32 * u, 24 * u, 45 * u, 37 * u); c.drawPath(q, p); }
        }
    }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b); String who = getIntent().getStringExtra("who"); who = who == null ? "Pretend call" : who; getWindow().setStatusBarColor(0xFF161D33); getWindow().setNavigationBarColor(0xFF0C1020);
        LinearLayout l = new LinearLayout(this); l.setOrientation(LinearLayout.VERTICAL); l.setGravity(Gravity.CENTER_HORIZONTAL); l.setPadding(dp(28), dp(150), dp(28), dp(40)); l.setBackground(new GradientDrawable(GradientDrawable.Orientation.TOP_BOTTOM, new int[]{0xFF161D33, 0xFF0C1020}));
        TextView face = text(who.substring(0, 1).toUpperCase(), 44, 0xFFDCE4FF, true); GradientDrawable g = new GradientDrawable(); g.setShape(GradientDrawable.OVAL); g.setColor(0xFF33406B); face.setBackground(g); l.addView(face, new LinearLayout.LayoutParams(dp(116), dp(116)));
        TextView n = text(who, 28, Color.WHITE, true); n.setPadding(0, dp(22), 0, dp(6)); l.addView(n); boolean ar = getIntent().getBooleanExtra("ar", false); time = text(ar ? "جارٍ الاتصال" : "Calling", 17, 0xFFA9B4D6, false); l.addView(time); l.addView(new Space(this), new LinearLayout.LayoutParams(1, 0, 1));
        LinearLayout r = new LinearLayout(this); r.setGravity(Gravity.CENTER); String[] w = ar ? new String[]{"كتم الصوت", "مكبر الصوت", "لوحة المفاتيح"} : new String[]{"Mute", "Speaker", "Keypad"};
        for (int i = 0; i < 3; i++) { LinearLayout c = new LinearLayout(this); c.setOrientation(LinearLayout.VERTICAL); c.setGravity(Gravity.CENTER); c.addView(new Knob(this, i), new LinearLayout.LayoutParams(dp(64), dp(64))); TextView t = text(w[i], 14, 0xFFA9B4D6, false); t.setPadding(0, dp(8), 0, 0); c.addView(t); r.addView(c, new LinearLayout.LayoutParams(0, -2, 1)); }
        l.addView(r, new LinearLayout.LayoutParams(-1, -2)); LinearLayout.LayoutParams e = new LinearLayout.LayoutParams(dp(72), dp(72)); e.topMargin = dp(34); l.addView(new Knob(this, 3), e); setContentView(l); if (getIntent().getBooleanExtra("stay", false)) getWindow().addFlags(128); new Thread(this::run).start();
    }
    @Override protected void onDestroy() { on = false; h.removeCallbacksAndMessages(null); super.onDestroy(); }
    private final Runnable tick = new Runnable() { @Override public void run() { long s = (SystemClock.elapsedRealtime() - began) / 1000; time.setText(String.format(java.util.Locale.US, "%02d:%02d", s / 60, s % 60)); h.postDelayed(this, 250); } };

    private void run() {
        AudioManager am = getSystemService(AudioManager.class); am.setMode(AudioManager.MODE_IN_COMMUNICATION); boolean loud = !getIntent().getBooleanExtra("ear", false); int old = am.getStreamVolume(AudioManager.STREAM_VOICE_CALL);
        for (AudioDeviceInfo d : am.getAvailableCommunicationDevices()) if (d.getType() == (loud ? AudioDeviceInfo.TYPE_BUILTIN_SPEAKER : AudioDeviceInfo.TYPE_BUILTIN_EARPIECE)) am.setCommunicationDevice(d);
        int want = (int) (am.getStreamMaxVolume(AudioManager.STREAM_VOICE_CALL) * getIntent().getFloatExtra("volume", .8f)); am.setStreamVolume(AudioManager.STREAM_VOICE_CALL, want, 0); Log.i("VGCALL", "BEGIN"); began = SystemClock.elapsedRealtime(); h.post(tick); SystemClock.sleep(getIntent().getIntExtra("wait", 3000));
        am.setStreamVolume(AudioManager.STREAM_VOICE_CALL, want == 1 ? 2 : want - 1, 0); am.setStreamVolume(AudioManager.STREAM_VOICE_CALL, want, 0); // again, now that the loudspeaker is really on: the phone keeps one volume for each output
        AudioTrack t = new AudioTrack.Builder().setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build()).setAudioFormat(new AudioFormat.Builder().setSampleRate(16000).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()).setBufferSizeInBytes(32000).build(); t.play();
        try { for (String n : getIntent().getStringExtra("clips").split(",")) { if (!on) break; byte[] x = getAssets().open(n).readAllBytes(); Log.i("VGCALL", n); for (int i = 0; i < x.length && on; i += 3200) t.write(x, i, Math.min(3200, x.length - i)); t.write(new byte[16000], 0, 16000); } } catch (Exception e) { Log.e("VGCALL", "failed", e); }
        for (int i = getIntent().getIntExtra("after", 1500); i > 0 && on; i -= 100) SystemClock.sleep(100); t.release(); am.setStreamVolume(AudioManager.STREAM_VOICE_CALL, old, 0); am.clearCommunicationDevice(); am.setMode(AudioManager.MODE_NORMAL); Log.i("VGCALL", "END"); finishAndRemoveTask();
    }
}
