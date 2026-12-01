import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."

// Paired slider + exact numeric text input. Fixes the old 180px-slider-only
// ergonomics for wide ranges like max_tokens (16..65536) or exact temperature.
ColumnLayout {
    id: root
    property string label: ""
    property string hint: ""
    property real from: 0
    property real to: 1
    property real stepSize: 0.05
    property real value: 0
    property int decimals: stepSize < 1 ? 2 : 0
    property bool enabledControl: true

    signal edited(real newValue)

    spacing: 4

    RowLayout {
        Layout.fillWidth: true
        spacing: 8
        Label {
            text: root.label
            color: AppTheme.text
            font.pixelSize: AppTheme.fontSmall
            font.weight: Font.Medium
            Layout.fillWidth: true
            elide: Text.ElideRight
        }
        Rectangle {
            Layout.preferredWidth: 78
            Layout.preferredHeight: 26
            radius: AppTheme.radiusSmall
            color: AppTheme.surface
            border.color: numInput.activeFocus ? AppTheme.borderFocus : AppTheme.border
            TextInput {
                id: numInput
                anchors.fill: parent
                anchors.leftMargin: 6
                anchors.rightMargin: 6
                verticalAlignment: TextInput.AlignVCenter
                horizontalAlignment: TextInput.AlignRight
                color: AppTheme.text
                font.family: "monospace"
                font.pixelSize: AppTheme.fontSmall
                selectByMouse: true
                enabled: root.enabledControl
                text: Number(root.value).toFixed(root.decimals)
                onEditingFinished: {
                    var n = parseFloat(text)
                    if (isNaN(n)) {
                        text = Number(root.value).toFixed(root.decimals)
                        return
                    }
                    n = Math.max(root.from, Math.min(root.to, n))
                    if (root.decimals === 0) n = Math.round(n)
                    if (n !== root.value) root.edited(n)
                    text = Number(n).toFixed(root.decimals)
                }
            }
        }
    }

    AppSlider {
        Layout.fillWidth: true
        from: root.from
        to: root.to
        stepSize: root.stepSize
        value: root.value
        enabled: root.enabledControl
        onMoved: {
            var v = root.decimals === 0 ? Math.round(value) : Number(value.toFixed(root.decimals))
            root.edited(v)
        }
    }

    Label {
        visible: root.hint !== ""
        Layout.fillWidth: true
        text: root.hint
        color: AppTheme.textFaint
        font.pixelSize: AppTheme.fontSmall
        wrapMode: Text.WordWrap
    }
}
