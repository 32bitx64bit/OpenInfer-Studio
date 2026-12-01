import QtQuick
import ".."

// Compact clickable pill filter chip (category filters, log levels, quick ctx).
Rectangle {
    id: root
    property string text: ""
    property bool active: false
    property color tone: AppTheme.accent
    signal clicked()

    implicitHeight: 28
    implicitWidth: lbl.implicitWidth + 22
    radius: AppTheme.radiusPill
    color: active ? Qt.alpha(tone, 0.16)
         : chipHover.hovered ? AppTheme.surfaceHover : AppTheme.surface
    border.color: active ? Qt.alpha(tone, 0.55) : AppTheme.border
    Behavior on color { ColorAnimation { duration: AppTheme.motionFast } }
    Behavior on border.color { ColorAnimation { duration: AppTheme.motionFast } }

    HoverHandler { id: chipHover }
    Text {
        id: lbl
        anchors.centerIn: parent
        text: root.text
        color: root.active ? root.tone : AppTheme.textDim
        font.pixelSize: AppTheme.fontSmall
        font.weight: root.active ? Font.DemiBold : Font.Normal
    }
    MouseArea {
        anchors.fill: parent
        cursorShape: Qt.PointingHandCursor
        onClicked: root.clicked()
    }
}
