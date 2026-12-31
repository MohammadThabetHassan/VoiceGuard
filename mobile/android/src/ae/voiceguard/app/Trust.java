package ae.voiceguard.app;

import android.app.Activity;
import android.content.*;
import android.database.Cursor;
import android.net.Uri;
import android.provider.ContactsContract.CommonDataKinds.Phone;
import android.widget.Toast;

/** The one person to ask before acting, chosen in the contacts app. The app has no access to the contacts themselves. */
final class Trust {
    static String name(Context c) { return Prefs.of(c).getString("trust_name", ""); }
    static void forget(Context c) { Prefs.of(c).edit().remove("trust_name").remove("trust_number").apply(); }
    static void pick(Activity a, int id) { try { a.startActivityForResult(new Intent(Intent.ACTION_PICK, Phone.CONTENT_URI), id); } catch (ActivityNotFoundException e) { toast(a, R.string.no_app); } }
    static void picked(Activity a, Uri u) {
        try (Cursor c = a.getContentResolver().query(u, new String[]{Phone.DISPLAY_NAME, Phone.NUMBER}, null, null, null)) {
            if (c == null || !c.moveToFirst() || c.getString(1) == null || c.getString(1).trim().isEmpty()) { toast(a, R.string.trust_bad); return; }
            String n = c.getString(0); Prefs.of(a).edit().putString("trust_name", n == null || n.isEmpty() ? c.getString(1) : n).putString("trust_number", c.getString(1)).apply();
        } catch (RuntimeException e) { toast(a, R.string.trust_bad); }
    }
    /** Opens the phone app with the number filled in; the user presses call. Without a person: just the phone app. */
    static void call(Activity a) { String n = Prefs.of(a).getString("trust_number", ""); go(a, n.isEmpty() ? new Intent(Intent.ACTION_DIAL) : new Intent(Intent.ACTION_DIAL, Uri.fromParts("tel", n, null))); }
    /** Dubai Police's own page for reporting cybercrime, in the browser: this app has no internet access. */
    static void report(Activity a) { go(a, new Intent(Intent.ACTION_VIEW, Uri.parse("https://ecrimehub.gov.ae/" + (a.getResources().getConfiguration().getLocales().get(0).getLanguage().equals("ar") ? "ar" : "en") + "/report-and-recover"))); }
    /** The line "call back" names the person once there is one. */
    static String line(Context c) { String n = name(c); return n.isEmpty() ? c.getString(R.string.step_call) : c.getString(R.string.step_trust, n); }

    private static void go(Activity a, Intent i) { try { a.startActivity(i); } catch (ActivityNotFoundException e) { toast(a, R.string.no_app); } }
    private static void toast(Context c, int s) { Toast.makeText(c, s, Toast.LENGTH_LONG).show(); }
}
