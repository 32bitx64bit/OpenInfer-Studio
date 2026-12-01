import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Global Active Instances Popover: shows ALL running llama-server & sd-server
// processes from any workspace with 1-click Console, Load Config, and Unload.
Popup {
    id: root
    property var store
    signal openConsole(string modelId)
    signal openLoadStudio(string modelId)
    signal openModels()

    width: 400
    height: Math.min(460, Math.max(180, contentCol.implicitHeight + 2))
    padding: 0
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside

    background: Rectangle {
        color: AppTheme.surface
        border.color: AppTheme.border
        radius: AppTheme.radius
    }

    readonly property var combinedRows: {
        var out = []
        var inst = (root.store && root.store.instances) ? root.store.instances : []
        for (var i = 0; i < inst.length; i++) {
            var x = inst[i]
            if (!x) continue
            if (["ready", "busy", "loading", "starting", "sleeping"].indexOf(x.state) >= 0) {
                out.push({
                    "kind": "llm",
                    "model_id": x.model_id,
                    "alias": x.model_alias || x.model_id,
                    "state": x.state,
                    "port": x.port || 0,
                    "backend": x.backend || "",
                    "runtime_id": x.runtime_id || "",
                    "detail": ""
                })
            }
        }
        var ms = (root.store && root.store.mediaServers) ? root.store.mediaServers : []
        for (var j = 0; j < ms.length; j++) {
            var s = ms[j]
            if (!s) continue
            if (["ready", "starting"].indexOf(s.state) >= 0) {
                var m = root.store ? root.store.modelById(s.model_id) : null
                out.push({
                    "kind": "sd",
                    "model_id": s.model_id,
                    "alias": (m && m.alias) ? m.alias : s.model_id,
                    "state": s.state,
                    "port": s.port || 0,
                    "backend": s.backend || "sd.cpp",
                    "runtime_id": s.runtime_id || "",
                    "detail": s.detail || ""
                })
            }
        }
        return out
    }

    ColumnLayout {
        id: contentCol
        anchors.fill: parent
        spacing: 0

        // Header
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 50
            color: AppTheme.sidebar
            radius: AppTheme.radius
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 14
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 1
                    Label {
                        text: "Active Inference Processes"
                        color: AppTheme.text
                        font.pixelSize: AppTheme.fontBody
                        font.weight: Font.DemiBold
                    }
                    Label {
                        text: "Managed llama-server & sd-server loopback pool"
                        color: AppTheme.textFaint
                        font.pixelSize: AppTheme.fontSmall
                    }
                }
                AppButton {
                    text: "Refresh"
                    flat: true
                    onClicked: {
                        if (root.store) {
                            root.store.refreshInstances()
                            root.store.refreshMediaServers()
                        }
                    }
                }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }
        }

        // List
        Flickable {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 88
            Layout.maximumHeight: 340
            contentWidth: width
            contentHeight: rowsCol.implicitHeight + 20
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            ColumnLayout {
                id: rowsCol
                x: 10; y: 10
                width: parent.width - 20
                spacing: 8

                Label {
                    visible: root.combinedRows.length === 0
                    Layout.fillWidth: true
                    Layout.topMargin: 20
                    Layout.bottomMargin: 20
                    horizontalAlignment: Text.AlignHCenter
                    text: "No models are currently loaded in memory."
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                }

                Repeater {
                    model: root.combinedRows
                    delegate: Rectangle {
                        required property var modelData
                        readonly property var act: (root.store && root.store.liveActivity) ? root.store.liveActivity[modelData.model_id] : null
                        Layout.fillWidth: true
                        implicitHeight: rowCol.implicitHeight + 16
                        radius: AppTheme.radiusSmall
                        color: AppTheme.bg
                        border.color: AppTheme.borderSubtle

                        ColumnLayout {
                            id: rowCol
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8
                                StatusDot { state: modelData.state }
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 1
                                    Label {
                                        text: modelData.alias
                                        color: AppTheme.text
                                        font.pixelSize: AppTheme.fontBody
                                        font.weight: Font.DemiBold
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Label {
                                        text: (modelData.kind === "sd" ? "sd-server" : "llama-server")
                                            + (modelData.port > 0 ? " · :" + modelData.port : "")
                                            + (modelData.backend ? " · " + modelData.backend : "")
                                            + (modelData.detail ? " · " + modelData.detail : "")
                                        color: AppTheme.textFaint
                                        font.family: "monospace"
                                        font.pixelSize: AppTheme.fontSmall
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                }
                                Tag {
                                    text: modelData.state
                                    tone: AppTheme.stateColor(modelData.state)
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Label {
                                    text: (act && act.busy)
                                        ? AppTheme.tokensPerSec(act.tokens_per_second) + " · " + act.active_requests + " req"
                                        : (modelData.kind === "sd" ? "Media server" : "Idle")
                                    color: (act && act.busy) ? AppTheme.success : AppTheme.textDim
                                    font.family: "monospace"
                                    font.pixelSize: AppTheme.fontSmall
                                }
                                Item { Layout.fillWidth: true }
                                AppButton {
                                    visible: modelData.kind === "llm"
                                    text: "Console"
                                    flat: true
                                    onClicked: {
                                        root.close()
                                        root.openConsole(modelData.model_id)
                                    }
                                }
                                AppButton {
                                    text: "Unload"
                                    danger: true
                                    onClicked: if (root.store) root.store.unloadModel(modelData.model_id)
                                }
                            }
                        }
                    }
                }
            }
        }

        // Footer
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 38
            color: AppTheme.sidebar
            Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: AppTheme.border }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 14
                Label {
                    text: root.store && root.store.totalVramBytes > 0
                        ? "GPU VRAM: " + AppTheme.bytes(root.store.totalVramBytes) + " detected"
                        : "System RAM: " + AppTheme.bytes(root.store ? root.store.totalRamBytes : 0)
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                }
                Item { Layout.fillWidth: true }
                AppButton {
                    text: "Manage Models →"
                    flat: true
                    onClicked: {
                        root.close()
                        root.openModels()
                    }
                }
            }
        }
    }
}
