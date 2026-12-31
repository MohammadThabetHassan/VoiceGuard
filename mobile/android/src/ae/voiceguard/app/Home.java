package ae.voiceguard.app;

import android.Manifest;
import android.app.AlertDialog;
import android.content.*;
import android.content.pm.PackageManager;
import android.os.*;
import android.provider.Settings;
import android.text.format.DateFormat;
import android.view.*;
import android.widget.*;
import java.text.SimpleDateFormat;
import java.time.*;
import java.util.*;

/** The three pages behind the bar at the bottom: check a voice, look back, settings. */
public class Home extends Screen {
    private static final int FILE = 1, MIC = 2, PERSON = 3;
    private static final int[] TABS = {R.id.tab_home, R.id.tab_history, R.id.tab_settings}, PAGES = {R.id.page_home, R.id.page_history, R.id.page_settings};
    private int tab;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b); setContentView(R.layout.home); edge(findViewById(R.id.root), findViewById(R.id.pages), findViewById(R.id.nav));
        for (int i = 0; i < 3; i++) { int k = i; findViewById(TABS[i]).setOnClickListener(v -> tab(k)); }
        ((Orb) findViewById(R.id.orb)).idle(); findViewById(R.id.orb).setOnClickListener(v -> { v.performHapticFeedback(HapticFeedbackConstants.CONFIRM); listen(); }); findViewById(R.id.first).setOnClickListener(v -> tab(0));
        findViewById(R.id.file).setOnClickListener(v -> startActivityForResult(new Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*").putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"audio/*", "video/*", "application/ogg"}), FILE));
        findViewById(R.id.examples).setOnClickListener(v -> { boolean open = findViewById(R.id.pick).getVisibility() != View.VISIBLE; show(R.id.pick, open); if (open) findViewById(R.id.page_home).post(() -> ((ScrollView) findViewById(R.id.page_home)).fullScroll(View.FOCUS_DOWN)); });
        findViewById(R.id.real).setOnClickListener(v -> startActivity(new Intent(this, ResultScreen.class).putExtra("example", "real.wav"))); findViewById(R.id.fake).setOnClickListener(v -> startActivity(new Intent(this, ResultScreen.class).putExtra("example", "ai.wav")));
        for (int i : new int[]{R.id.mic, R.id.mic_line}) findViewById(i).setOnClickListener(v -> askMic()); for (int i : new int[]{R.id.access, R.id.access_line}) findViewById(i).setOnClickListener(v -> askAccess());
        Switch auto = findViewById(R.id.auto); auto.setChecked(Prefs.auto(this)); auto.setOnCheckedChangeListener((v, on) -> { Prefs.of(this).edit().putBoolean("auto", on).apply(); refresh(); });
        RadioGroup g = findViewById(R.id.language); String l = Prefs.language(this); g.check(l.equals("ar") ? R.id.ar : l.equals("en") ? R.id.en : R.id.phone); g.setOnCheckedChangeListener((x, id) -> { Prefs.of(this).edit().putString("language", id == R.id.ar ? "ar" : id == R.id.en ? "en" : "").apply(); recreate(); });
        findViewById(R.id.trust).setOnClickListener(v -> Trust.pick(this, PERSON)); findViewById(R.id.trust_off).setOnClickListener(v -> { Trust.forget(this); refresh(); });
        findViewById(R.id.wipe).setOnClickListener(v -> { History.clear(this); refresh(); Toast.makeText(this, R.string.wiped, Toast.LENGTH_SHORT).show(); });
        try { text(R.id.about).setText(getString(R.string.about_text, getPackageManager().getPackageInfo(getPackageName(), 0).versionName)); } catch (PackageManager.NameNotFoundException e) { throw new IllegalStateException(e); }
        tab(b == null ? 0 : b.getInt("tab")); handle(getIntent());
    }
    @Override protected void onSaveInstanceState(Bundle b) { super.onSaveInstanceState(b); b.putInt("tab", tab); }
    @Override public void onBackPressed() { if (tab != 0) tab(0); else super.onBackPressed(); }
    private void tab(int k) { tab = k; for (int i = 0; i < 3; i++) { show(PAGES[i], i == k); findViewById(TABS[i]).setAlpha(i == k ? 1 : .6f); findViewById(TABS[i]).setSelected(i == k); } Look.light(findViewById(R.id.pages), Look.IDLE, k == 0 ? .29f : -.25f); refresh(); } // the lists stay calm: their light comes from above the page

    @Override protected void onNewIntent(Intent i) { super.onNewIntent(i); setIntent(i); handle(i); }
    private void handle(Intent i) {
        int e = i.getIntExtra("error", 0); if (e == R.string.mic_busy || e == R.string.model_bad) new AlertDialog.Builder(this).setMessage(e).setPositiveButton(R.string.done, null).show();
        if (i.getBooleanExtra("listen", false)) listen(); i.removeExtra("error"); i.removeExtra("listen");
    }

    private boolean mic() { return checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED; }
    private void listen() { if (!mic()) { askMic(); return; } Guard.lastResult = 0; if (Guard.start(this)) startActivity(new Intent(this, LiveScreen.class)); }
    private void askMic() {
        if (mic() || Prefs.of(this).getBoolean("asked", false) && !shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO)) startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, android.net.Uri.fromParts("package", getPackageName(), null))); // given already, or refused for good: only the settings change it
        else requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MIC);
    }
    @Override public void onRequestPermissionsResult(int id, String[] p, int[] r) { if (r.length > 0) Prefs.of(this).edit().putBoolean("asked", r[0] != PackageManager.PERMISSION_GRANTED).apply(); refresh(); }
    private void askAccess() {
        String key = new ComponentName(this, Access.class).flattenToString(); Bundle b = new Bundle(); b.putString(":settings:fragment_args_key", key); // the page scrolls to our line where the phone supports it
        new AlertDialog.Builder(this).setTitle(R.string.setup_access).setMessage(R.string.access_dialog).setNegativeButton(R.string.not_now, null).setPositiveButton(R.string.open_settings, (d, w) -> startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS).putExtra(":settings:fragment_args_key", key).putExtra(":settings:show_fragment_args", b))).show();
    }
    @Override protected void onActivityResult(int id, int ok, Intent i) {
        if (id == PERSON && ok == RESULT_OK && i != null && i.getData() != null) { Trust.picked(this, i.getData()); refresh(); return; }
        if (id != FILE || ok != RESULT_OK || i == null || i.getData() == null) return;
        Intent r = new Intent(this, ResultScreen.class).setAction(Intent.ACTION_SEND).putExtra(Intent.EXTRA_STREAM, i.getData()).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION); r.setClipData(ClipData.newRawUri("", i.getData())); startActivity(r);
    }

    @Override protected void onResume() { super.onResume(); Access.changed = () -> runOnUiThread(this::refresh); refresh(); }
    @Override protected void onPause() { Access.changed = null; super.onPause(); }
    private void refresh() {
        boolean mic = mic(), access = Access.on(), ready = mic && access, auto = Prefs.auto(this); show(R.id.setup, !ready); show(R.id.mic, !mic); show(R.id.access, !access);
        TextView chip = findViewById(R.id.chip); chip.setText(!ready ? R.string.chip_todo : auto ? R.string.chip_on : R.string.chip_off); chip.setTextColor(getColor(ready && auto ? R.color.human : R.color.unsure)); chip.setBackgroundResource(ready && auto ? R.drawable.chip : R.drawable.chip_todo);
        android.graphics.drawable.Drawable d = getDrawable(R.drawable.i_shield).mutate(); int z = (int) (17 * getResources().getDisplayMetrics().density); d.setBounds(0, 0, z, z); d.setTint(chip.getCurrentTextColor()); chip.setCompoundDrawablesRelative(d, null, null, null); chip.setCompoundDrawablePadding(z / 3);
        chip.setOnClickListener(v -> { if (ready) tab(2); else findViewById(R.id.page_home).post(() -> ((ScrollView) findViewById(R.id.page_home)).smoothScrollTo(0, findViewById(R.id.setup).getTop())); });
        text(R.id.tap).setText(Guard.now == null ? R.string.tap_title : R.string.tap_open); text(R.id.mic_is).setText(mic ? R.string.is_on : R.string.is_off); text(R.id.access_is).setText(access ? R.string.is_on : R.string.is_off); if (tab == 1) list(); if (tab == 0) front(); String who = Trust.name(this); text(R.id.trust_is).setText(who.isEmpty() ? getString(R.string.trust_none) : who); show(R.id.trust_off, !who.isEmpty());
    }
    private SimpleDateFormat format(String day) { Locale here = getResources().getConfiguration().getLocales().get(0); return new SimpleDateFormat(DateFormat.getBestDateTimePattern(here, day + (DateFormat.is24HourFormat(this) ? "Hm" : "hma")), here); }

    private void row(LinearLayout l, History.Item t, String when) {
        View v = getLayoutInflater().inflate(R.layout.item, l, false); TextView n = v.findViewById(R.id.name); ImageView i = v.findViewById(R.id.icon); int k = t.verdict; n.setText(ResultScreen.word(k));
        i.setImageResource(k == Live.AI ? R.drawable.i_warn : k == Live.UNSURE ? R.drawable.i_ask : k == Live.HUMAN ? R.drawable.i_check : R.drawable.i_few); i.setBackgroundResource(k == Live.AI ? R.drawable.t_ai : k == Live.UNSURE ? R.drawable.t_unsure : k == Live.HUMAN ? R.drawable.t_human : R.drawable.t_white);
        ((TextView) v.findViewById(R.id.when)).setText(getString(ResultScreen.source(t.source)) + ", " + clock(t.seconds) + "\n" + when); ((Ribbon) v.findViewById(R.id.strip)).show(t.track().squeeze(12), false, true); v.setOnClickListener(x -> startActivity(new Intent(this, ResultScreen.class).putExtra("time", t.time))); l.addView(v);
    }
    private void list() {
        LinearLayout l = findViewById(R.id.list); l.removeAllViews(); List<History.Item> all = History.all(this); show(R.id.first, all.isEmpty()); int ai = 0; LocalDate last = null, now = LocalDate.now(); Locale here = getResources().getConfiguration().getLocales().get(0); SimpleDateFormat hour = format("");
        for (History.Item t : all) {
            if (t.verdict == Live.AI) ai++; LocalDate d = Instant.ofEpochMilli(t.time).atZone(ZoneId.systemDefault()).toLocalDate();
            if (!d.equals(last)) { last = d; TextView h = new TextView(this, null, 0, R.style.Title); h.setText(d.equals(now) ? getString(R.string.today) : d.equals(now.minusDays(1)) ? getString(R.string.yesterday) : new SimpleDateFormat(DateFormat.getBestDateTimePattern(here, "EEEEdMMMM"), here).format(new Date(t.time))); LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-1, -2); p.topMargin = (int) (18 * getResources().getDisplayMetrics().density); l.addView(h, p); }
            row(l, t, hour.format(new Date(t.time)));
        }
        text(R.id.sum).setText(all.isEmpty() ? getString(R.string.history_none) : getString(R.string.history_sum, all.size(), ai));
    }
    /** The front page also shows the newest result and one of three tips, a new one each day. */
    private void front() { LinearLayout l = findViewById(R.id.latest); l.removeAllViews(); List<History.Item> all = History.all(this); if (!all.isEmpty()) row(l, all.get(0), getString(R.string.latest) + ", " + format("dMMM").format(new Date(all.get(0).time))); text(R.id.tip).setText(new int[]{R.string.tip_1, R.string.tip_2, R.string.tip_3}[LocalDate.now().getDayOfYear() % 3]); }
}
