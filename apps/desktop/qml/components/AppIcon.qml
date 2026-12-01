import QtQuick
import QtQuick.Shapes
import ".."

// Crisp vector icons via QtQuick.Shapes + PathSvg (24x24 viewBox).
// Eliminates mismatched Unicode glyphs across platforms.
Item {
    id: root
    property string name: "chat"
    property int size: 16
    property color color: AppTheme.text
    property real strokeWidth: 1.8

    implicitWidth: size
    implicitHeight: size

    readonly property string svgPath: {
        switch (name) {
        case "chat":     return "M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"
        case "models":   return "M12 2L3 7v10l9 5 9-5V7l-9-5z M3.3 7L12 12l8.7-5 M12 22V12"
        case "studio":   return "M3 3h7v7H3z M14 3h7v7h-7z M14 14h7v7h-7z M10 6.5h4 M17.5 10v4"
        case "quant":    return "M5 5h14v14H5z M12 2v20 M2 12h20"
        case "ops":      return "M2 4h20v6H2z M2 14h20v6H2z M6 7h0.01 M6 17h0.01"
        case "search":   return "M11 19a8 8 0 1 0 0-16 8 8 0 0 0 0 16z M21 21l-4.35-4.35"
        case "activity": return "M12 3v12 M7 10l5 5 5-5 M5 21h14"
        case "settings": return "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"
        case "loop":     return "M17 2l4 4-4 4 M3 11v-1a4 4 0 0 1 4-4h14 M7 22l-4-4 4-4 M21 13v1a4 4 0 0 1-4 4H3"
        case "play":     return "M6 4l14 8-14 8V4z"
        case "stop":     return "M6 6h12v12H6z"
        case "console":  return "M4 17l6-5-6-5 M12 19h8"
        case "sliders":  return "M4 21v-7 M4 10V3 M12 21v-9 M12 8V3 M20 21v-5 M20 12V3 M1 14h6 M9 8h6 M17 16h6"
        case "sidebar":  return "M3 3h18v18H3z M9 3v18"
        case "copy":     return "M9 9h11v11H9z M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"
        case "refresh":  return "M21 12a9 9 0 1 1-2.64-6.36L21 8 M21 3v5h-5"
        case "plus":     return "M12 5v14 M5 12h14"
        case "close":    return "M18 6L6 18 M6 6l12 12"
        case "star":     return "M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"
        case "trash":    return "M3 6h18 M8 6V4h8v2 M19 6l-1 14H6L5 6"
        case "warning":  return "M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z M12 9v4 M12 17h0.01"
        case "check":    return "M20 6L9 17l-5-5"
        case "chevron-down":  return "M6 9l6 6 6-6"
        case "chevron-up":    return "M18 15l-6-6-6 6"
        case "chevron-left":  return "M15 18l-6-6 6-6"
        case "chevron-right": return "M9 18l6-6-6-6"
        case "folder":   return "M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"
        case "audio":    return "M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z M19 10v2a7 7 0 0 1-14 0v-2 M12 19v4 M8 23h8"
        case "tools":    return "M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"
        case "plug":     return "M12 22v-5 M9 8V2 M15 8V2 M18 8v5a6 6 0 0 1-12 0V8z"
        default:         return "M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20z"
        }
    }

    Shape {
        anchors.fill: parent
        antialiasing: true
        transform: Scale {
            xScale: (root.width > 0 ? root.width : root.size) / 24.0
            yScale: (root.height > 0 ? root.height : root.size) / 24.0
        }
        ShapePath {
            fillColor: root.name === "star-filled" ? root.color : "transparent"
            strokeColor: root.color
            strokeWidth: root.strokeWidth
            capStyle: ShapePath.RoundCap
            joinStyle: ShapePath.RoundJoin
            PathSvg { path: root.name === "star-filled" ? "M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z" : root.svgPath }
        }
    }
}
