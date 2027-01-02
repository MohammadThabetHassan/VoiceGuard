package ae.voiceguard.app;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.*;
import android.media.*;
import android.os.*;
import android.util.Log;
import java.util.Arrays;

/** Listens while a call or a conversation runs, and warns. The sound lives in memory for a few seconds and is gone. */
public class Guard extends Service {
    /** What is going on, for the screen, the badge and the notification. Null when not listening. */
    static final class State {
        final Track track = new Track(); final long since = SystemClock.elapsedRealtime();
        volatile int verdict = Live.LISTENING, warned = -1; volatile double score = Double.NaN; volatile int pieces, heard, still; volatile boolean call, speakerOff, blocked;
        /** 20 seconds on speaker without three clear pieces, or none since then: most likely the call is too quiet. */
        boolean faint() { return call && !speakerOff && !blocked && warned < 0 && (verdict == Live.LISTENING ? heard : still) >= 40; }
        int seconds() { return (int) ((SystemClock.elapsedRealtime() - since) / 1000); }
    }
    static volatile State now;
    static volatile long lastResult; // the time stamp of the newest saved call, for the screen that was watching
    static volatile int lastError;
    private static final int HALF = Detector.RATE / 2, NOTE = 1, WARNING = 2, OFFER = 3, LONGEST = 2 * 3600 * 2;
    private volatile boolean on;

    /** False if Android does not let us start now, for example from the background. */
    static boolean start(Context c) {
        if (now != null) return true;
        if (c.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) return false;
        try { c.startForegroundService(new Intent(c, Guard.class)); return true; } catch (IllegalStateException | SecurityException e) { Log.w("VoiceGuard", "cannot start from here", e); return false; }
    }
    static void stop(Context c) { c.stopService(new Intent(c, Guard.class)); }

    /** A quiet invitation, when a call began and listening could not start by itself. */
    static void offer(Context c) {
        Context t = Prefs.wrap(c); boolean mic = c.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
        note(c).notify(OFFER, new Notification.Builder(c, "warn").setSmallIcon(R.drawable.note).setContentTitle(t.getString(R.string.n_call)).setContentText(t.getString(mic ? R.string.n_call_tap : R.string.n_mic)).setAutoCancel(true).setTimeoutAfter(60000).setContentIntent(open(c, new Intent(c, Home.class).putExtra("listen", mic), 3)).build());
    }
    private static PendingIntent open(Context c, Intent i, int id) { return PendingIntent.getActivity(c, id, i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK), PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT); }
    private static NotificationManager note(Context c) {
        NotificationManager m = c.getSystemService(NotificationManager.class); Context t = Prefs.wrap(c);
        m.createNotificationChannel(new NotificationChannel("listen", t.getString(R.string.ch_listen), NotificationManager.IMPORTANCE_LOW));
        NotificationChannel w = new NotificationChannel("warn", t.getString(R.string.ch_warn), NotificationManager.IMPORTANCE_HIGH); w.setSound(null, null); w.enableVibration(false); // no sound: the caller would hear it; the phone vibrates by itself
        m.createNotificationChannel(w); return m;
    }

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public int onStartCommand(Intent i, int flags, int id) {
        note(this).cancel(OFFER); startForeground(NOTE, status(), ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
        if (i != null && "stop".equals(i.getAction())) { on = false; stopSelf(); return START_NOT_STICKY; }
        if (!on) { on = true; lastError = 0; State s = new State(); now = s; new Thread(() -> listen(s), "listen").start(); Access.watch(); }
        return START_NOT_STICKY;
    }
    @Override public void onDestroy() { on = false; }

    private Notification status() {
        Context t = Prefs.wrap(this); State s = now; PendingIntent stop = PendingIntent.getService(this, 1, new Intent(this, Guard.class).setAction("stop"), PendingIntent.FLAG_IMMUTABLE);
        return new Notification.Builder(this, "listen").setSmallIcon(R.drawable.note).setContentTitle(t.getString(R.string.n_listen)).setContentText(t.getString(LiveScreen.word(s == null ? Live.LISTENING : s.verdict))).setOngoing(true).setOnlyAlertOnce(true).setForegroundServiceBehavior(Notification.FOREGROUND_SERVICE_IMMEDIATE)
            .setContentIntent(open(this, new Intent(this, LiveScreen.class), 0)).addAction(new Notification.Action.Builder(null, t.getString(R.string.stop), stop).build()).build();
    }

    private void warn(State s) {
        s.warned = s.seconds(); Context t = Prefs.wrap(this); PendingIntent p = open(this, new Intent(this, LiveScreen.class), 0);
        getSystemService(VibratorManager.class).getDefaultVibrator().vibrate(VibrationEffect.createWaveform(new long[]{0, 500, 200, 500, 200, 900}, -1), new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_ALARM).build());
        if (!getSystemService(PowerManager.class).isInteractive()) Access.light(); // the phone lies there with a dark screen
        if (!LiveScreen.visible) note(this).notify(WARNING, new Notification.Builder(this, "warn").setSmallIcon(R.drawable.note).setColor(getColor(R.color.live_ai)).setContentTitle(t.getString(R.string.v_ai)).setContentText(t.getString(R.string.d_ai)).setStyle(new Notification.BigTextStyle().bigText(t.getString(R.string.d_ai))).setCategory(Notification.CATEGORY_ALARM).setAutoCancel(true).setContentIntent(p).setFullScreenIntent(p, true).build());
    }

    private void listen(State s) {
        AudioManager am = getSystemService(AudioManager.class); Live live = new Live(); AudioRecord r = null; int half = 0, quiet = 0; boolean wasCall = false;
        try (Detector d = Model.open(this)) {
            // The only source that Android 12 lets an accessibility app use during a call. The buffer holds 4 s, so a slow moment loses nothing.
            r = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, Detector.RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Detector.RATE * 8);
            if (r.getState() == AudioRecord.STATE_INITIALIZED) r.startRecording();
            if (r.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) { lastError = R.string.mic_busy; return; }
            short[] b = new short[HALF];
            for (; on && half < LONGEST; half++) {
                int n = 0, c = 0; while (n < HALF && (c = r.read(b, n, HALF - n)) > 0) n += c;
                if (c <= 0) { lastError = R.string.mic_busy; return; }
                int mode = am.getMode(); s.call = mode == AudioManager.MODE_IN_CALL || mode == AudioManager.MODE_IN_COMMUNICATION;
                if (s.call) { wasCall = true; quiet = 0; } else if (wasCall && ++quiet >= 4) break; // the call is over
                s.speakerOff = s.call && !am.isSpeakerphoneOn(); // then only the owner is heard, and that would look like a human caller
                AudioRecordingConfiguration f = r.getActiveRecordingConfiguration(); boolean nothing = true; for (short v : b) if (v != 0) { nothing = false; break; }
                s.blocked = nothing || f != null && f.isClientSilenced();
                if (s.speakerOff || s.blocked) { s.track.add(-120); s.track.add(-120); s.track.mark(2, Track.QUIET); continue; }
                float[] x = new float[HALF]; for (int i = 0; i < HALF; i++) x[i] = b[i] / 32768f;
                s.track.add(Live.db(x, 0, HALF / 2)); s.track.add(Live.db(x, HALF / 2, HALF / 2)); float[] piece = live.hear(x); s.heard++; s.still++;
                if (piece == null) { if (live.idle()) s.track.mark(8, Track.QUIET); continue; }
                long began = SystemClock.elapsedRealtime(); double score = d.score(piece); s.track.mark(8, live.clear() || score > Live.WARN ? Track.kind(score, Live.WARN) : Track.QUIET); boolean alarm = live.add(score); int before = s.verdict; if (live.clear()) s.still = 0; s.pieces = live.count(); s.score = live.score(); s.verdict = live.verdict();
                Log.i("VoiceGuard", "piece " + String.format(java.util.Locale.US, "%.2f", score) + (live.clear() ? " clear" : " faint") + " loud " + Math.round(Live.db(piece, 0, piece.length)) + " verdict " + s.verdict + " in " + (SystemClock.elapsedRealtime() - began) + " ms"); // a number, never sound
                if (alarm) warn(s);
                if (s.verdict != before) note(this).notify(NOTE, status());
            }
        } catch (Exception e) { Log.e("VoiceGuard", "listening stopped", e); lastError = R.string.model_bad;
        } finally {
            if (r != null) r.release(); // below: a call where nobody was heard is no result
            if (lastError == 0 && half > 4 && (live.overall() != Live.LISTENING || LiveScreen.visible)) { History.Item t = new History.Item(); t.time = System.currentTimeMillis(); t.source = wasCall ? "call" : "room"; t.seconds = half / 2; t.verdict = live.overall(); t.score = live.overallScore(); t.warned = s.warned; Track q = s.track.squeeze(80); t.level = q.levels(); t.kind = q.kinds(); History.add(this, t); lastResult = t.time; }
            on = false; if (now == s) now = null; stopSelf();
        }
    }
}
