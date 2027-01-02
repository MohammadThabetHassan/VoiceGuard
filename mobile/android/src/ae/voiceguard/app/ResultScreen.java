package ae.voiceguard.app;

import android.content.*;
import android.content.res.AssetFileDescriptor;
import android.database.Cursor;
import android.media.MediaPlayer;
import android.net.Uri;
import android.os.*;
import android.provider.OpenableColumns;
import android.util.Log;
import android.widget.Button;
import java.io.IOException;

/** One answer: a recording being checked, or a result from before. */
public class ResultScreen extends Screen {
    private final Handler h = new Handler(Looper.getMainLooper());
    private volatile boolean gone; private MediaPlayer player; private History.Item item; private Uri uri; private String example; private int paused; private boolean fresh; private Look.Glow glow;

    static int word(int v) { return v == Live.AI ? R.string.v_ai : v == Live.UNSURE ? R.string.v_unsure : v == Live.HUMAN ? R.string.v_human : R.string.v_none; }
    static int source(String s) { return s.equals("call") ? R.string.src_call : s.equals("room") ? R.string.src_room : R.string.src_file; }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b); setContentView(R.layout.result); getWindow().setNavigationBarColor(android.graphics.Color.TRANSPARENT); android.view.View r = findViewById(R.id.root); glow = Look.light(r, Live.LISTENING, .27f); edge(r, r, r); orb().state(Live.LISTENING); orb().idle(); orb().part(0); text(R.id.verdict).setText(R.string.checking);
        findViewById(R.id.done).setOnClickListener(v -> close()); findViewById(R.id.play).setOnClickListener(v -> play());
        findViewById(R.id.delete).setOnClickListener(v -> { History.remove(this, item.time); close(); });
        findViewById(R.id.share).setOnClickListener(v -> startActivity(Intent.createChooser(new Intent(Intent.ACTION_SEND).setType("text/plain").putExtra(Intent.EXTRA_TEXT, getString(R.string.share_text, getString(word(item.verdict)), getString(advice(item)))), null)));
        Intent i = getIntent(); long time = b != null && b.containsKey("time") ? b.getLong("time") : i.getLongExtra("time", 0); String e = i.getStringExtra("example"); example = "real.wav".equals(e) || "ai.wav".equals(e) ? e : null;
        if (Intent.ACTION_SEND.equals(i.getAction())) uri = i.getParcelableExtra(Intent.EXTRA_STREAM); if (uri != null && !"content".equals(uri.getScheme())) uri = null;
        if (time != 0) { item = History.find(this, time); if (item == null) close(); else show(item); }
        else if (uri == null && example == null) fail(R.string.bad_file); else { text(R.id.what).setText(R.string.opening); new Thread(this::check, "check").start(); }
    }
    /** Another recording was shared while this answer was open: start again with it. */
    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); setIntent(i); fresh = true; recreate(); }
    @Override protected void onSaveInstanceState(Bundle b) { super.onSaveInstanceState(b); if (item != null && example == null && !fresh) b.putLong("time", item.time); }
    @Override protected void onDestroy() { gone = true; h.removeCallbacksAndMessages(null); if (player != null) player.release(); super.onDestroy(); }
    @Override protected void onPause() { if (player != null && player.isPlaying()) play(); super.onPause(); }
    /** Opened from another app: back to it, and the old answer does not wait there for the next recording. */
    private void close() { if (isTaskRoot()) finishAndRemoveTask(); else finish(); }

    private Orb orb() { return findViewById(R.id.orb); }
    private void look(int state) { Look.fade(glow, state); orb().state(state); }
    private void ui(Runnable r) { h.post(() -> { if (!gone) r.run(); }); }
    private void fail(int why) { orb().part(-1); text(R.id.verdict).setText(R.string.v_none); if (why == R.string.bad_file) text(R.id.verdict).setText(R.string.src_file); text(R.id.what).setText(why); }

    private void open(MediaPlayer p) throws IOException { if (uri != null) p.setDataSource(this, uri); else try (AssetFileDescriptor f = getAssets().openFd(example)) { p.setDataSource(f); } }

    private void check() {
        float[] x; Detector d = null;
        try {
            x = Sound.read(e -> { if (uri != null) e.setDataSource(this, uri, null); else try (AssetFileDescriptor f = getAssets().openFd(example)) { e.setDataSource(f); } });
        } catch (IOException | SecurityException e) { Log.w("VoiceGuard", "file", e); ui(() -> fail(R.string.bad_file)); return; }
        if (x.length < Detector.RATE || Live.db(x, 0, x.length) < -60) { ui(() -> fail(R.string.silent_file)); return; }
        try {
            d = Model.open(this); int[] at = Detector.starts(x.length); double[] s = new double[at.length]; double sum = 0;
            for (int i = 0; i < at.length && !gone; i++) { int part = i + 1; ui(() -> { text(R.id.verdict).setText(R.string.checking); text(R.id.what).setText(getString(R.string.checking_part, part, at.length)); orb().part((float) part / at.length); }); s[i] = d.score(Detector.cut(x, at[i])); sum += s[i]; }
            if (gone) return;
            double mean = sum / s.length; Log.i("VoiceGuard", "file " + String.format(java.util.Locale.US, "%.2f", mean) + " from " + s.length + " pieces"); // a number, never sound
            History.Item t = new History.Item(); t.time = System.currentTimeMillis(); t.source = "file"; t.name = name(); t.seconds = Math.round(x.length / (float) Detector.RATE); t.score = mean; t.verdict = mean > Detector.FAKE ? Live.AI : mean > Detector.UNSURE ? Live.UNSURE : Live.HUMAN;
            Track q = strip(x, at, s).squeeze(80); t.level = q.levels(); t.kind = q.kinds(); if (example == null) History.add(this, t); ui(() -> show(t));
        } catch (Exception e) { Log.e("VoiceGuard", "check", e); ui(() -> fail(R.string.model_bad)); } finally { if (d != null) try { d.close(); } catch (ai.onnxruntime.OrtException e) { Log.w("VoiceGuard", "close", e); } }
    }

    /** Each quarter second gets the mean score of the pieces that hold it; between far-apart pieces of a long file, the nearest one. */
    private static Track strip(float[] x, int[] at, double[] s) {
        int bar = Detector.RATE / Track.PER_SECOND, n = Math.max(1, x.length / bar); double[] db = new double[n]; double top = -120; for (int i = 0; i < n; i++) top = Math.max(top, db[i] = Live.db(x, i * bar, bar)); Track t = new Track();
        for (int i = 0; i < n; i++) {
            int mid = i * bar + bar / 2, near = 0; double sum = 0; int k = 0;
            for (int j = 0; j < at.length; j++) { if (mid >= at[j] && mid < at[j] + Detector.PIECE) { sum += s[j]; k++; } if (Math.abs(at[j] + Detector.PIECE / 2 - mid) < Math.abs(at[near] + Detector.PIECE / 2 - mid)) near = j; }
            t.add((db[i] - top) * 1.3 - 30); t.mark(1, db[i] < top - 40 ? Track.QUIET : Track.kind(k > 0 ? sum / k : s[near], Detector.FAKE));
        }
        return t;
    }

    private String name() {
        if (uri == null) return "";
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) { return c != null && c.moveToFirst() && c.getString(0) != null ? c.getString(0) : ""; } catch (RuntimeException e) { return ""; }
    }
    private static int advice(History.Item t) { return t.verdict == Live.AI ? t.source.equals("file") ? R.string.d_ai_file : R.string.d_ai : t.verdict == Live.UNSURE ? R.string.d_unsure : t.verdict == Live.HUMAN ? R.string.d_human : R.string.d_none; }

    private void show(History.Item t) {
        item = t; boolean file = t.source.equals("file"), ai = t.verdict == Live.AI; look(t.verdict); orb().whole(t.track()); orb().part(-1); text(R.id.verdict).setText(word(t.verdict)); text(R.id.what).setText(ai ? t.warned >= 0 ? getString(R.string.warned_at, clock(t.warned)) : "" : getString(advice(t))); show(R.id.what, text(R.id.what).length() > 0);
        String from = example != null ? getString(example.equals("ai.wav") ? R.string.example_ai : R.string.example_real) : t.name.isEmpty() ? getString(source(t.source)) : t.name; text(R.id.time).setText(from + ", " + clock(t.seconds)); boolean sound = uri != null || example != null;
        show(R.id.rest, true); boolean doubt = t.verdict == Live.UNSURE; show(R.id.steps, ai || doubt); findViewById(R.id.steps).setBackgroundResource(ai ? R.drawable.card_ai : R.drawable.card); show(R.id.step_a, ai); show(R.id.step_c, ai); show(R.id.step_d, ai); text(R.id.step_one).setText(file ? R.string.step_wait : R.string.step_hang); text(R.id.step_who).setText(Trust.line(this)); findViewById(R.id.step_b).setOnClickListener(v -> Trust.call(this)); findViewById(R.id.step_d).setOnClickListener(v -> Trust.report(this)); show(R.id.meter_box, !Double.isNaN(t.score)); ((Meter) findViewById(R.id.meter)).show(t.score, file ? Detector.FAKE : Live.WARN); show(R.id.play, sound); if (sound) orb().setOnClickListener(v -> play()); show(R.id.delete, example == null); show(R.id.short_file, file && t.seconds < 4); show(R.id.music, ai || t.verdict == Live.UNSURE);
    }

    private static void face(Button b, boolean on) { b.setText(on ? R.string.pause : R.string.play); b.setCompoundDrawablesRelativeWithIntrinsicBounds(on ? R.drawable.i_pausew : R.drawable.i_playw, 0, 0, 0); }

    private void play() {
        Button b = findViewById(R.id.play);
        if (player != null && player.isPlaying()) { paused = player.getCurrentPosition(); player.pause(); face(b, false); return; }
        try {
            if (player == null) { player = new MediaPlayer(); open(player); player.prepare(); player.setOnCompletionListener(p -> { paused = 0; face(b, false); orb().part(-1); }); }
            player.seekTo(paused); player.start(); face(b, true); h.post(new Runnable() { @Override public void run() { if (player.isPlaying()) { orb().part(player.getCurrentPosition() / (float) Math.max(1, player.getDuration())); h.postDelayed(this, 50); } } });
        } catch (IOException | IllegalStateException e) { Log.w("VoiceGuard", "play", e); show(R.id.play, false); }
    }
}
