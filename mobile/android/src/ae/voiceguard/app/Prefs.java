package ae.voiceguard.app;

import android.content.*;
import android.content.res.Configuration;
import java.util.Locale;

final class Prefs {
    static SharedPreferences of(Context c) { return c.getSharedPreferences("settings", Context.MODE_PRIVATE); }
    static boolean auto(Context c) { return of(c).getBoolean("auto", true); }
    static String language(Context c) { return of(c).getString("language", ""); }
    /** The chosen language, also inside the services. */
    static Context wrap(Context c) {
        String l = language(c); if (l.isEmpty()) return c;
        Configuration f = new Configuration(c.getResources().getConfiguration()); f.setLocale(l.equals("ar") ? Locale.forLanguageTag("ar-AE-u-nu-latn") : new Locale(l)); /* the Emirates write 1, 2, 3 */ return c.createConfigurationContext(f);
    }
}
