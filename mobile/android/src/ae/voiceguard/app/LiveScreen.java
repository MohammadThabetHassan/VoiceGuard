package ae.voiceguard.app;

import android.content.*;
import android.graphics.Color;
import android.os.*;
import android.transition.TransitionManager;
import android.view.*;

/** During a call: the whole screen is the answer. */
public class LiveScreen extends Screen {
    static volatile boolean visible;
    private final Handler h = new Handler(Looper.getMainLooper());
    private int look = Live.LISTENING; private long started; private double needle; private Look.Glow glow;
    private final Runnable tick = new Runnable() { @Override public void run() { if (draw()) h.postDelayed(this, 200); } };

    static int word(int verdict) { return verdict == Live.AI ? R.string.v_ai : verdict == Live.UNSURE ? R.string.v_unsure_live : verdict == Live.HUMAN ? R.string.v_human_live : R.string.v_listening; }
    /** The look of the moment. Without the other person's voice there is nothing to colour. */
    static int look(Guard.State s) { return s.verdict == Live.AI ? Live.AI : s.speakerOff || s.blocked ? Live.LISTENING : s.verdict; }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b); setContentView(R.layout.live); getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); getWindow().setNavigationBarColor(Color.TRANSPARENT); View r = findViewById(R.id.root); glow = Look.light(r, look, .27f); edge(r, r, r); orb().state(look); needle = Double.NaN; ((Meter) findViewById(R.id.meter)).show(needle, Live.WARN); findViewById(R.id.ends).setVisibility(View.INVISIBLE); show(R.id.step_d, false); findViewById(R.id.step_b).setOnClickListener(v -> Trust.call(this));
        findViewById(R.id.stop).setOnClickListener(v -> Guard.stop(this)); findViewById(R.id.hide).setOnClickListener(v -> moveTaskToBack(true));
    }
    /** The warning needs the room for what to do: everything has to fit without scrolling. */
    private void small() { TransitionManager.beginDelayedTransition(findViewById(R.id.root)); ViewGroup.LayoutParams p = orb().getLayoutParams(); p.height = (int) (284 * getResources().getDisplayMetrics().density); orb().setLayoutParams(p); text(R.id.what).setMinLines(1); }
    private Orb orb() { return findViewById(R.id.orb); }
    @Override protected void onResume() { super.onResume(); visible = true; started = SystemClock.elapsedRealtime(); h.post(tick); }
    @Override protected void onPause() { visible = false; h.removeCallbacks(tick); super.onPause(); }

    private boolean draw() {
        Guard.State s = Guard.now;
        if (s == null) {
            if (Guard.lastResult == 0 && Guard.lastError == 0 && SystemClock.elapsedRealtime() - started < 1500) return true; // the listener is still starting
            if (Guard.lastError != 0) startActivity(new Intent(this, Home.class).putExtra("error", Guard.lastError)); else if (Guard.lastResult != 0) startActivity(new Intent(this, ResultScreen.class).putExtra("time", Guard.lastResult));
            Guard.lastResult = 0; finish(); return false;
        }
        int l = look(s); if (l != look) { look = l; Look.fade(glow, l); orb().state(l); if (l == Live.AI) small(); }
        boolean ai = l == Live.AI; orb().live(s.track); text(R.id.verdict).setText(word(l)); show(R.id.steps, ai); if (ai) text(R.id.step_who).setText(Trust.line(this));
        text(R.id.what).setText(s.warned >= 0 ? getString(R.string.warned_at, clock(s.warned)) : getString(s.blocked && s.call && !Access.on() ? R.string.blocked : s.speakerOff ? R.string.speaker_off : s.faint() ? R.string.faint : l == Live.UNSURE ? R.string.d_unsure_live : l == Live.HUMAN ? R.string.d_human_live : R.string.d_listening)); if (l == Live.LISTENING && s.pieces > 0 && s.pieces < 3 && !s.speakerOff && !s.blocked && !s.faint()) text(R.id.what).setText(getString(R.string.collecting, s.pieces));
        text(R.id.time).setText(clock(s.seconds())); double n = s.score; if (Double.isNaN(n)) ((Meter) findViewById(R.id.meter)).collect(Math.min(3, s.pieces)); else if (n != needle) { needle = n; findViewById(R.id.ends).setVisibility(View.VISIBLE); ((Meter) findViewById(R.id.meter)).show(n, Live.WARN); } return true;
    }
}
