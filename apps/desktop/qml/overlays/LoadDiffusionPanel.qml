import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Decoupled stable-diffusion.cpp load panel embedded inside LoadStudioDrawer
// when configuring an image/video generator checkpoint.
ColumnLayout {
    id: root
    property var store
    property var api
    property var model: null
    property var sdSettings: ({})
    property var preview: null
    property var components: []
    property string sourceRepo: ""
    property int missingCount: 0
    property double missingBytes: 0
    property bool fetching: false
    property string errorText: ""

    signal settingChanged(string key, var value)
    signal fetchMissingRequested()

    spacing: 12

    // Component readiness report
    Card {
        Layout.fillWidth: true
        visible: root.components.length > 0
        implicitHeight: compCol.implicitHeight + 24
        ColumnLayout {
            id: compCol
            anchors.fill: parent
            anchors.margins: 12
            spacing: 8
            RowLayout {
                Layout.fillWidth: true
                Label { text: "Pipeline Components"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                AppButton {
                    visible: root.missingCount > 0 && root.sourceRepo !== "" && !root.fetching
                    text: "Download missing (" + AppTheme.bytes(root.missingBytes) + ")"
                    primary: true
                    onClicked: root.fetchMissingRequested()
                }
                Label {
                    visible: root.fetching
                    text: "Downloading companions…"
                    color: AppTheme.info
                    font.pixelSize: AppTheme.fontSmall
                }
            }
            Repeater {
                model: root.components
                delegate: RowLayout {
                    required property var modelData
                    Layout.fillWidth: true
                    spacing: 8
                    Tag {
                        text: modelData.role || "part"
                        tone: modelData.status === "ready" ? AppTheme.success
                            : modelData.status === "incompatible" ? AppTheme.danger : AppTheme.warning
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 1
                        Label {
                            text: AppTheme.baseName(modelData.path || modelData.repo_path || modelData.label || "—")
                            color: AppTheme.text
                            font.family: "monospace"
                            font.pixelSize: AppTheme.fontSmall
                            elide: Text.ElideMiddle
                            Layout.fillWidth: true
                        }
                        Label {
                            visible: !!(modelData.reason && modelData.reason !== "")
                            text: modelData.reason || ""
                            color: modelData.status === "incompatible" ? AppTheme.danger : AppTheme.textDim
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }
                    }
                    Label {
                        text: modelData.status || ""
                        color: modelData.status === "ready" ? AppTheme.success
                            : modelData.status === "incompatible" ? AppTheme.danger : AppTheme.warning
                        font.pixelSize: AppTheme.fontSmall
                        font.weight: Font.DemiBold
                    }
                }
            }
        }
    }

    // Core sd.cpp toggles
    Card {
        Layout.fillWidth: true
        implicitHeight: sdOptCol.implicitHeight + 24
        ColumnLayout {
            id: sdOptCol
            anchors.fill: parent
            anchors.margins: 12
            spacing: 10
            Label { text: "stable-diffusion.cpp Options"; color: AppTheme.text; font.weight: Font.DemiBold }

            RowLayout {
                Layout.fillWidth: true
                Label { text: "Flash Attention"; color: AppTheme.text; Layout.fillWidth: true }
                AppSwitch {
                    checked: !!root.sdSettings.flash_attention
                    onToggled: root.settingChanged("flash_attention", checked)
                }
            }
            RowLayout {
                Layout.fillWidth: true
                Label { text: "VAE Tiling (reduces peak VRAM)"; color: AppTheme.text; Layout.fillWidth: true }
                AppSwitch {
                    checked: !!root.sdSettings.vae_tiling
                    onToggled: root.settingChanged("vae_tiling", checked)
                }
            }
            RowLayout {
                Layout.fillWidth: true
                Label { text: "Offload encoders / weights to CPU when idle"; color: AppTheme.text; Layout.fillWidth: true }
                AppSwitch {
                    checked: !!root.sdSettings.offload_to_cpu
                    onToggled: root.settingChanged("offload_to_cpu", checked)
                }
            }
            RowLayout {
                Layout.fillWidth: true
                Label { text: "Temporal tiling (video VAEs)"; color: AppTheme.text; Layout.fillWidth: true }
                AppSwitch {
                    checked: !!root.sdSettings.temporal_tiling
                    onToggled: root.settingChanged("temporal_tiling", checked)
                }
            }

            FormField {
                Layout.fillWidth: true
                label: "Max VRAM cap"
                argName: "--max-vram"
                hint: "Optional cap (e.g. 16G or 0 to disable HIP reserve)."
                AppTextField {
                    width: parent.width
                    placeholderText: "Auto"
                    text: root.sdSettings.max_vram || ""
                    onEditingFinished: root.settingChanged("max_vram", text.trim())
                }
            }

            FormField {
                Layout.fillWidth: true
                label: "Extra raw arguments"
                hint: "Space-separated sd-server flags validated against runtime --help."
                AppTextField {
                    width: parent.width
                    placeholderText: "e.g. --vae /path/to/vae.safetensors"
                    text: root.sdSettings.raw_args || ""
                    onEditingFinished: root.settingChanged("raw_args", text.trim())
                }
            }
        }
    }

    // Warnings & generated command preview
    Card {
        Layout.fillWidth: true
        visible: !!(root.preview && ((root.preview.warnings && root.preview.warnings.length > 0) || root.preview.command))
        implicitHeight: prevCol.implicitHeight + 24
        ColumnLayout {
            id: prevCol
            anchors.fill: parent
            anchors.margins: 12
            spacing: 8
            Repeater {
                model: (root.preview && root.preview.warnings) ? root.preview.warnings : []
                delegate: Label {
                    required property var modelData
                    Layout.fillWidth: true
                    text: "⚠ " + String(modelData)
                    color: AppTheme.warning
                    font.pixelSize: AppTheme.fontSmall
                    wrapMode: Text.WordWrap
                }
            }
            Label {
                visible: !!(root.preview && root.preview.command)
                text: "Generated sd-server Command"
                color: AppTheme.textFaint
                font.pixelSize: AppTheme.fontSmall
                font.weight: Font.DemiBold
            }
            Rectangle {
                visible: !!(root.preview && root.preview.command)
                Layout.fillWidth: true
                implicitHeight: cmdText.implicitHeight + 16
                radius: AppTheme.radiusSmall
                color: AppTheme.bg
                border.color: AppTheme.borderSubtle
                TextEdit {
                    id: cmdText
                    anchors.fill: parent
                    anchors.margins: 8
                    readOnly: true
                    selectByMouse: true
                    wrapMode: TextEdit.WrapAnywhere
                    color: AppTheme.textDim
                    font.family: "monospace"
                    font.pixelSize: AppTheme.fontSmall
                    text: (root.preview && root.preview.command) ? root.preview.command : ""
                }
            }
        }
    }

    Label {
        visible: root.errorText !== ""
        Layout.fillWidth: true
        text: root.errorText
        color: AppTheme.danger
        wrapMode: Text.WordWrap
    }
}
