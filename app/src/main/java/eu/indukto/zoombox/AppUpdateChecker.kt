package eu.indukto.zoombox

import android.content.Context
import android.content.Intent
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

data class AppUpdateInfo(
    val latestVersion: String,
    val currentVersion: String,
    val releaseTitle: String,
    val changelogLines: List<String>,
    val releasePageUrl: String,
    val directApkUrl: String
)

/**
 * v8.4.0 Lightweight GitHub Release Update Checker:
 * Queries the public GitHub Releases API once on each app launch (non-blocking IO, silent offline failover)
 * so users immediately see new releases, feature improvements, and bug fixes without manual checking.
 */
object AppUpdateChecker {
    private const val REPO_OWNER = "fadzlanboop"
    private const val REPO_NAME = "terasframe-ai"
    private const val LATEST_RELEASE_API = "https://api.github.com/repos/$REPO_OWNER/$REPO_NAME/releases/latest"
    private const val FALLBACK_RELEASE_URL = "https://github.com/$REPO_OWNER/$REPO_NAME/releases/latest"
    private const val FALLBACK_APK_URL = "https://github.com/$REPO_OWNER/$REPO_NAME/releases/latest/download/TerasFrame-latest.apk"
    private const val TIMEOUT_MS = 6_000

    suspend fun checkForUpdate(currentVersionName: String): AppUpdateInfo? = withContext(Dispatchers.IO) {
        runCatching {
            val conn = (URL(LATEST_RELEASE_API).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = TIMEOUT_MS
                readTimeout = TIMEOUT_MS
                setRequestProperty("Accept", "application/vnd.github+json")
                setRequestProperty("User-Agent", "TerasFrame-Android/$currentVersionName")
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                conn.disconnect()
                return@runCatching null
            }
            val bodyStr = conn.inputStream.bufferedReader().use { it.readText() }
            conn.disconnect()

            val json = JSONObject(bodyStr)
            if (json.optBoolean("draft", false)) return@runCatching null

            val rawTag = json.optString("tag_name", "").trim()
            if (rawTag.isBlank()) return@runCatching null

            val remoteParsed = parseVersion(rawTag)
            val localParsed = parseVersion(currentVersionName)
            if (!isNewerVersion(remote = remoteParsed, local = localParsed)) {
                return@runCatching null
            }

            val releaseUrl = json.optString("html_url", "").ifBlank { FALLBACK_RELEASE_URL }
            var apkUrl = FALLBACK_APK_URL
            val assets = json.optJSONArray("assets")
            if (assets != null) {
                for (i in 0 until assets.length()) {
                    val asset = assets.optJSONObject(i) ?: continue
                    val name = asset.optString("name", "")
                    val dl = asset.optString("browser_download_url", "")
                    if (name.endsWith(".apk", ignoreCase = true) && dl.isNotBlank()) {
                        apkUrl = dl
                        if (name.contains("latest", ignoreCase = true)) break
                    }
                }
            }

            val cleanLatest = rawTag.removePrefix("v").removePrefix("V")
            val releaseTitle = json.optString("name", "").ifBlank { "TerasFrame v$cleanLatest" }
            val rawNotes = json.optString("body", "")
            val changelog = parseChangelogLines(rawNotes)

            AppUpdateInfo(
                latestVersion = cleanLatest,
                currentVersion = currentVersionName.removePrefix("v").removePrefix("V"),
                releaseTitle = releaseTitle,
                changelogLines = changelog,
                releasePageUrl = releaseUrl,
                directApkUrl = apkUrl
            )
        }.getOrNull()
    }

    fun openUrlInBrowser(context: Context, url: String) {
        runCatching {
            val intent = Intent(Intent.ACTION_VIEW, Uri.parse(url)).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(intent)
        }
    }

    private data class ParsedVersion(val major: Int, val minor: Int, val patch: Int, val build: Int)

    private fun parseVersion(raw: String): ParsedVersion {
        val clean = raw.trim().removePrefix("v").removePrefix("V")
        val semMatch = Regex("""(\d+)\.(\d+)(?:\.(\d+))?""").find(clean)
        val major = semMatch?.groupValues?.getOrNull(1)?.toIntOrNull() ?: 0
        val minor = semMatch?.groupValues?.getOrNull(2)?.toIntOrNull() ?: 0
        val patch = semMatch?.groupValues?.getOrNull(3)?.toIntOrNull() ?: 0
        val buildMatch = Regex("""-b(\d+)""", RegexOption.IGNORE_CASE).find(clean)
        val build = buildMatch?.groupValues?.getOrNull(1)?.toIntOrNull() ?: 0
        return ParsedVersion(major, minor, patch, build)
    }

    private fun isNewerVersion(remote: ParsedVersion, local: ParsedVersion): Boolean {
        if (remote.major != local.major) return remote.major > local.major
        if (remote.minor != local.minor) return remote.minor > local.minor
        if (remote.patch != local.patch) return remote.patch > local.patch
        if (remote.build > 0 && local.build > 0) return remote.build > local.build
        return false
    }

    private fun parseChangelogLines(rawBody: String): List<String> {
        val cleaned = rawBody
            .replace("
", "
")
            .lines()
            .map { line ->
                line.trim()
                    .removePrefix("### ")
                    .removePrefix("## ")
                    .removePrefix("# ")
                    .removePrefix("- ")
                    .removePrefix("* ")
                    .replace("**", "")
                    .replace("`", "")
                    .trim()
            }
            .filter { line ->
                line.isNotBlank() &&
                    !line.startsWith("http://", ignoreCase = true) &&
                    !line.startsWith("https://", ignoreCase = true) &&
                    !line.startsWith("Direct Download", ignoreCase = true) &&
                    line != "---"
            }
            .take(8)
        return cleaned.ifEmpty {
            listOf(
                "Penyempurnaan performa kamera dan kestabilan AI lokal.",
                "Perbaikan bug serta peningkatan kualitas hasil foto."
            )
        }
    }
}
