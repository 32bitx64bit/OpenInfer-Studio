pragma Singleton
import QtQuick

// OpenInfer Studio 2.0 theme. High-clarity surfaces, calm hierarchy,
// dedicated looped-architecture accent, and readable 12px+ typography.
QtObject {
    // mode: "system" | "dark" | "light"
    property string mode: "system"
    readonly property bool dark: mode === "dark"
        || (mode === "system" && Qt.styleHints.colorScheme === Qt.ColorScheme.Dark)

    // Surfaces (depth-layered for clean visual separation)
    readonly property color bg:              dark ? "#0c1116" : "#f5f7fa"
    readonly property color bgAlt:           dark ? "#121820" : "#edf1f5"
    readonly property color sidebar:         dark ? "#10161d" : "#eef2f6"
    readonly property color content:         dark ? "#141b24" : "#f9fbfc"
    readonly property color surface:         dark ? "#17202a" : "#ffffff"
    readonly property color surfaceHi:       dark ? "#202b38" : "#f0f4f8"
    readonly property color surfaceHover:    dark ? "#1d2834" : "#e7eef3"
    readonly property color surfaceSelected: dark ? "#143736" : "#dcf2ee"
    readonly property color border:          dark ? "#283543" : "#d3dde6"
    readonly property color borderSubtle:    dark ? "#1e2935" : "#e2eaf0"
    readonly property color borderFocus:     dark ? "#46d9c8" : "#0b877a"
    readonly property color overlay:         dark ? "#b805080c" : "#660c141d"

    // Text
    readonly property color text:            dark ? "#eaf0f6" : "#15202b"
    readonly property color textDim:         dark ? "#97a6b6" : "#4d6073"
    readonly property color textFaint:       dark ? "#667687" : "#7e90a3"

    // Accents (OpenInfer teal/cyan identity + violet loop-core accent)
    readonly property color accent:          dark ? "#34c6b7" : "#0b877a"
    readonly property color accentHi:        dark ? "#4de0d0" : "#086b61"
    readonly property color onAccent:        dark ? "#05221d" : "#ffffff"
    readonly property color loop:            dark ? "#a78bfa" : "#6d42c7"

    // Status
    readonly property color success:         dark ? "#44c789" : "#167a4d"
    readonly property color warning:         dark ? "#eab454" : "#9c6500"
    readonly property color danger:          dark ? "#e86872" : "#c23535"
    readonly property color info:            dark ? "#60a5fa" : "#2563eb"

    // Metrics
    readonly property int radius: 10
    readonly property int radiusSmall: 6
    readonly property int radiusPill: 999
    readonly property int gapTight: 6
    readonly property int gap: 12
    readonly property int gapLoose: 18
    readonly property int padSmall: 10
    readonly property int pad: 16
    readonly property int padLarge: 24

    readonly property int fontSmall: 12
    readonly property int fontBody: 13
    readonly property int fontTitle: 15
    readonly property int fontHero: 20

    // Motion
    readonly property int motionFast: 110
    readonly property int motion: 170
    readonly property int motionSlow: 220
    readonly property int motionPulse: 750
    readonly property real motionPressScale: 0.98

    function ghost(c) {
        return Qt.rgba(c.r, c.g, c.b, 0)
    }

    function stateColor(state) {
        switch (state) {
        case "ready": case "complete": case "busy": return success
        case "loading": case "starting": case "active": case "queued": case "running": return info
        case "sleeping": case "paused": case "pausing": case "canceling": return warning
        case "failed": case "crashed": case "canceled": return danger
        default: return textFaint
        }
    }

    function bytes(n) {
        if (n === undefined || n === null || isNaN(n)) return "—"
        const units = ["B", "KiB", "MiB", "GiB", "TiB"]
        let v = Number(n), i = 0
        while (v >= 1024 && i < units.length - 1) { v /= 1024; i++ }
        return (i === 0 ? Math.round(v) : v.toFixed(1)) + " " + units[i]
    }

    function tokensPerSec(v) {
        return v && v > 0 ? Number(v).toFixed(1) + " tok/s" : "—"
    }

    // OS-safe basename helper (handles both POSIX / and Windows \ separators).
    function baseName(p) {
        var s = String(p || "")
        if (!s) return ""
        var parts = s.split(/[/\\]/)
        return parts[parts.length - 1] || s
    }

    // OS-safe file:// URL helper (Windows drive letters need file:///C:/...).
    function fileUrlForPath(p) {
        var s = String(p || "").replace(/\\/g, "/")
        if (!s) return ""
        if (s.indexOf("file://") === 0) return s
        if (s.charAt(0) === "/") return "file://" + s
        return "file:///" + s
    }

    function stripDynamicQuantPrefix(q) {
        var u = String(q || "").toUpperCase()
        if (u.indexOf("UD-") === 0) return u.substring(3)
        if (u.indexOf("OID-") === 0) return u.substring(4)
        return u
    }

    function isFullPrecisionQuant(q) {
        var u = stripDynamicQuantPrefix(q)
        return u === "" || u === "F32" || u === "F16" || u === "BF16"
    }

    function isUnslothDynamicQuant(q) {
        return String(q || "").toUpperCase().indexOf("UD-") === 0
    }

    function isOpenInferDynamicQuant(q) {
        return String(q || "").toUpperCase().indexOf("OID-") === 0
    }

    function quantTagTone(q) {
        if (isUnslothDynamicQuant(q)) return warning
        if (isOpenInferDynamicQuant(q)) return accent
        return info
    }

    function badgeTone(badge) {
        var s = String(badge || "")
        var u = s.toUpperCase()
        if (u.indexOf("LOOP") === 0) return loop
        if (u.indexOf("OID-") === 0) return accent
        if (u.indexOf("UD-") === 0) return warning
        if (u === "VISION" || u === "AUDIO" || u === "VISION+AUDIO" || u === "MTP") return info
        if (u === "IMAGE" || u === "VIDEO") return success
        if (u === "REASONING") return accentHi
        return textDim
    }

    function applyPalette(target) {
        if (!target || !target.palette) return
        target.palette.window = bg
        target.palette.windowText = text
        target.palette.base = surface
        target.palette.alternateBase = bgAlt
        target.palette.text = text
        target.palette.button = surfaceHi
        target.palette.buttonText = text
        target.palette.brightText = text
        target.palette.highlight = accent
        target.palette.highlightedText = onAccent
        target.palette.light = surfaceHi
        target.palette.mid = border
        target.palette.midlight = surface
        target.palette.dark = border
        target.palette.shadow = overlay
        target.palette.link = accent
        target.palette.linkVisited = accentHi
        target.palette.placeholderText = textFaint
        target.palette.toolTipBase = surfaceHi
        target.palette.toolTipText = text
    }

    function keepRows(current, incoming, key) {
        incoming = incoming || []
        current = current || []
        key = key || "id"
        if (current.length !== incoming.length) return incoming
        for (var i = 0; i < incoming.length; i++) {
            var a = current[i]
            var b = incoming[i]
            if (!a || !b || a[key] !== b[key] || a.state !== b.state) return incoming
        }
        return current
    }
}
