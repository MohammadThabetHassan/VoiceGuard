package ae.voiceguard.app;

import android.app.Activity;
import android.media.*;
import android.os.*;
import android.util.Log;
import java.util.*;

/** Test page, never in the app for users. Plays public clips from the phone's own loudspeaker, hears them with its own microphone and scores each whole, as in the exams. Nothing is stored; the log gets numbers. */
public class Probe extends Activity {
    @Override protected void onCreate(Bundle b) { super.onCreate(b); setShowWhenLocked(true); setTurnScreenOn(true); getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); new Thread(this::run).start(); }
    private void run() {
        AudioManager am = getSystemService(AudioManager.class); int old = am.getStreamVolume(AudioManager.STREAM_MUSIC); am.setStreamVolume(AudioManager.STREAM_MUSIC, (int) (am.getStreamMaxVolume(AudioManager.STREAM_MUSIC) * getIntent().getFloatExtra("volume", .7f)), 0);
        try (Detector d = Model.open(this)) {
            String[] f = Arrays.stream(getAssets().list("")).filter(x -> x.endsWith(".raw")).toArray(String[]::new); Arrays.sort(f, Comparator.comparing(x -> x.replaceAll("\\D", ""))); int from = getIntent().getIntExtra("from", 0), to = Math.min(f.length, getIntent().getIntExtra("to", f.length));
            for (int k = from; k < to && !isDestroyed(); k++) {
                byte[] raw = getAssets().open(f[k]).readAllBytes(); int n = raw.length / 2, m = n + 4800; float[] x = new float[m]; short[] s = new short[m];
                AudioRecord r = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, 16000, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, 128000); r.startRecording();
                AudioTrack t = new AudioTrack.Builder().setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build()).setAudioFormat(new AudioFormat.Builder().setSampleRate(16000).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build()).setTransferMode(AudioTrack.MODE_STATIC).setBufferSizeInBytes(raw.length).build();
                t.write(raw, 0, raw.length); t.play(); for (int i = 0, c; i < m && (c = r.read(s, i, m - i)) > 0; i += c) { } t.release(); r.release(); for (int i = 0; i < m; i++) x[i] = s[i] / 32768f;
                double sum = 0; int[] at = Detector.starts(m); for (int i : at) sum += d.score(Detector.cut(x, i)); Log.i("VGPROBE", String.format(Locale.US, "%s %.3f %.1f", f[k], sum / at.length, Live.db(x, 0, m)));
            }
        } catch (Exception e) { Log.e("VGPROBE", "failed", e); }
        am.setStreamVolume(AudioManager.STREAM_MUSIC, old, 0); Log.i("VGPROBE", "END"); finish();
    }
}
