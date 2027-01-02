package ae.voiceguard.app;

import android.app.Activity;
import android.content.Context;
import android.graphics.Insets;
import android.os.Bundle;
import android.view.*;
import android.widget.TextView;

/** What all screens share: the chosen language, and pages that run behind the status bar. */
abstract class Screen extends Activity {
    private String language;
    @Override protected void attachBaseContext(Context c) { super.attachBaseContext(Prefs.wrap(c)); }
    @Override protected void onCreate(Bundle b) { super.onCreate(b); language = Prefs.language(this); getWindow().getDecorView().setLayoutDirection(getResources().getConfiguration().getLayoutDirection()); getWindow().setDecorFitsSystemWindows(false); }
    @Override protected void onResume() { super.onResume(); if (!Prefs.language(this).equals(language)) recreate(); }
    /** Keeps the content clear of the bars: top gets the upper space, bottom the lower one. */
    void edge(View root, View top, View bottom) {
        int t = top.getPaddingTop(), b = bottom.getPaddingBottom();
        root.setOnApplyWindowInsetsListener((v, i) -> { Insets s = i.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout()); top.setPaddingRelative(top.getPaddingStart(), t + s.top, top.getPaddingEnd(), top == bottom ? b + s.bottom : top.getPaddingBottom()); if (top != bottom) bottom.setPaddingRelative(bottom.getPaddingStart(), bottom.getPaddingTop(), bottom.getPaddingEnd(), b + s.bottom); return WindowInsets.CONSUMED; });
    }
    TextView text(int id) { return findViewById(id); }
    void show(int id, boolean yes) { findViewById(id).setVisibility(yes ? View.VISIBLE : View.GONE); }
    static String clock(int seconds) { return String.format(java.util.Locale.US, "%d:%02d", seconds / 60, seconds % 60); }
}
