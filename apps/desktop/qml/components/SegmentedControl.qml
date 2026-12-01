import QtQuick
import QtQuick.Layouts
import ".."

// Clean segmented pill switcher (e.g. "My Library | Hugging Face Hub").
Rectangle {
    id: root
    // Array of { "id": string, "label": string }
    property var items: []
    property string currentId: ""
    signal selected(string id)

    implicitHeight: 32
    implicitWidth: row.implicitWidth + 6
    radius: AppTheme.radiusSmall + 2
    color: AppTheme.bg
    border.color: AppTheme.border

    RowLayout {
        id: row
        anchors.fill: parent
        anchors.margins: 3
        spacing: 2

        Repeater {
            model: root.items
            delegate: Rectangle {
                id: seg
                required property var modelData
                readonly property bool active: root.currentId === modelData.id
                Layout.fillHeight: true
                Layout.fillWidth: true
                implicitWidth: segLabel.implicitWidth + 22
                radius: AppTheme.radiusSmall
                color: active ? AppTheme.surface
                     : segHover.hovered ? AppTheme.surfaceHover : "transparent"
                border.color: active ? AppTheme.border : "transparent"
                Behavior on color { ColorAnimation { duration: AppTheme.motionFast } }

                HoverHandler { id: segHover }
                Text {
                    id: segLabel
                    anchors.centerIn: parent
                    text: seg.modelData.label
                    color: seg.active ? AppTheme.text : AppTheme.textDim
                    font.pixelSize: AppTheme.fontSmall
                    font.weight: seg.active ? Font.DemiBold : Font.Normal
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: root.selected(seg.modelData.id)
                }
            }
        }
    }
}
