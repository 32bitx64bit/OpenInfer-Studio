import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."

// Visualizes a looped transformer's physical vs recurrent execution stack:
//   Prologue (L0..start-1) -> [Loop Core Lstart..end-1 x N passes] -> Coda
Rectangle {
    id: root
    property var loop: null   // gguf.LoopInfo JSON object
    property string arch: ""

    visible: !!(loop && loop.is_looped)
    implicitHeight: col.implicitHeight + 24
    radius: AppTheme.radius
    color: AppTheme.surface
    border.color: Qt.alpha(AppTheme.loop, 0.45)

    readonly property int phys: loop ? (loop.physical_layers || 0) : 0
    readonly property int eff: loop ? (loop.effective_layers || phys) : 0
    readonly property int coreStart: loop ? (loop.core_start || 0) : 0
    readonly property int coreEnd: loop ? (loop.core_end || phys) : 0
    readonly property int loopCount: loop ? (loop.loop_count || 1) : 1

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            AppIcon { name: "loop"; size: 15; color: AppTheme.loop }
            Label {
                text: "Looped Layer Execution Stack"
                color: AppTheme.text
                font.pixelSize: AppTheme.fontBody
                font.weight: Font.DemiBold
                Layout.fillWidth: true
            }
            Tag {
                text: root.loopCount + "× Core · " + root.eff + "L eff"
                tone: AppTheme.loop
            }
        }

        // Prologue
        Rectangle {
            visible: root.coreStart > 0
            Layout.fillWidth: true
            Layout.preferredHeight: 28
            radius: AppTheme.radiusSmall
            color: AppTheme.bg
            border.color: AppTheme.borderSubtle
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 10
                Label { text: "Prologue"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                Item { Layout.fillWidth: true }
                Label {
                    text: "L0–L" + (root.coreStart - 1) + " · 1 pass"
                    color: AppTheme.textFaint
                    font.family: "monospace"
                    font.pixelSize: AppTheme.fontSmall
                }
            }
        }

        // Recurrent Core block
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: coreCol.implicitHeight + 16
            radius: AppTheme.radiusSmall
            color: Qt.alpha(AppTheme.loop, 0.08)
            border.color: Qt.alpha(AppTheme.loop, 0.5)
            ColumnLayout {
                id: coreCol
                anchors.fill: parent
                anchors.margins: 8
                spacing: 6
                RowLayout {
                    Layout.fillWidth: true
                    Label {
                        text: "Recurrent Core (shared weights, distinct KV per pass)"
                        color: AppTheme.loop
                        font.pixelSize: AppTheme.fontSmall
                        font.weight: Font.DemiBold
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                    }
                    Label {
                        text: "L" + root.coreStart + "–L" + Math.max(root.coreStart, root.coreEnd - 1) + " × " + root.loopCount
                        color: AppTheme.loop
                        font.family: "monospace"
                        font.pixelSize: AppTheme.fontSmall
                        font.weight: Font.DemiBold
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    Repeater {
                        model: Math.min(root.loopCount, 8)
                        delegate: Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: 24
                            radius: 5
                            color: Qt.alpha(AppTheme.loop, 0.16)
                            border.color: Qt.alpha(AppTheme.loop, 0.4)
                            Label {
                                anchors.centerIn: parent
                                text: "Pass " + (index + 1)
                                color: AppTheme.loop
                                font.family: "monospace"
                                font.pixelSize: AppTheme.fontSmall
                            }
                        }
                    }
                }
            }
        }

        // Coda
        Rectangle {
            visible: root.phys > 0 && root.coreEnd < root.phys
            Layout.fillWidth: true
            Layout.preferredHeight: 28
            radius: AppTheme.radiusSmall
            color: AppTheme.bg
            border.color: AppTheme.borderSubtle
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 10
                anchors.rightMargin: 10
                Label { text: "Coda"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                Item { Layout.fillWidth: true }
                Label {
                    text: "L" + root.coreEnd + "–L" + (root.phys - 1) + " · 1 pass"
                    color: AppTheme.textFaint
                    font.family: "monospace"
                    font.pixelSize: AppTheme.fontSmall
                }
            }
        }

        // Summary metrics
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 44
                radius: AppTheme.radiusSmall
                color: AppTheme.bg
                border.color: AppTheme.borderSubtle
                Column {
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.left: parent.left
                    anchors.leftMargin: 10
                    spacing: 1
                    Label { text: "Physical Weights"; color: AppTheme.textFaint; font.pixelSize: AppTheme.fontSmall }
                    Label { text: root.phys + " layers"; color: AppTheme.text; font.family: "monospace"; font.weight: Font.DemiBold; font.pixelSize: AppTheme.fontSmall }
                }
            }
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 44
                radius: AppTheme.radiusSmall
                color: AppTheme.bg
                border.color: AppTheme.borderSubtle
                Column {
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.left: parent.left
                    anchors.leftMargin: 10
                    spacing: 1
                    Label { text: "Effective KV Depth"; color: AppTheme.textFaint; font.pixelSize: AppTheme.fontSmall }
                    Label { text: root.eff + " layers"; color: AppTheme.loop; font.family: "monospace"; font.weight: Font.DemiBold; font.pixelSize: AppTheme.fontSmall }
                }
            }
        }
    }
}
