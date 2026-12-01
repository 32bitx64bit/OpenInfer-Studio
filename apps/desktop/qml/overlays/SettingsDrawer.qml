import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import ".."
import "../components"

// Global Settings Slide-Over Drawer: Appearance, Hardware Report, HF Keychain,
// Extra Model Directories, Load & Experimental options, About & Onboarding.
Drawer {
    id: root
    property var store
    property var api

    signal replayOnboarding()

    edge: Qt.RightEdge
    y: 0
    width: Math.min(500, parent ? parent.width - 48 : 500)
    height: parent ? parent.height : 700
    modal: true
    Overlay.modal: Rectangle { color: AppTheme.overlay }

    background: Rectangle {
        color: AppTheme.bg
        border.color: AppTheme.border
    }

    property var directories: []
    property bool hfConfigured: false

    onOpened: refreshExtras()

    function refreshExtras() {
        if (!api) return
        api.get("/api/v1/directories", function(st, data) {
            if (st === 200) root.directories = (data && data.directories) || []
        })
        api.get("/api/v1/hf/token", function(st, data) {
            if (st === 200) root.hfConfigured = !!(data && data.configured)
        })
    }

    FolderDialog {
        id: addDirDialog
        title: "Add model directory"
        onAccepted: {
            var p = String(selectedFolder).replace(/^file:\/\//, "")
            if (Qt.platform.os === "windows" && /^\/[A-Za-z]:/.test(p)) p = p.substring(1)
            root.api.post("/api/v1/directories", { "path": p }, function(st) {
                if (st === 201 || st === 200) {
                    root.refreshExtras()
                    if (root.store) {
                        root.store.scanModels()
                        root.store.toast("Added directory and started scan", "success")
                    }
                }
            })
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Header
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 52
            color: AppTheme.sidebar
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 12
                AppIcon { name: "settings"; size: 16; color: AppTheme.accent }
                Label {
                    text: "Settings"
                    color: AppTheme.text
                    font.pixelSize: AppTheme.fontTitle
                    font.weight: Font.DemiBold
                    Layout.fillWidth: true
                }
                AppButton { text: "✕"; flat: true; onClicked: root.close() }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }
        }

        Flickable {
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: width
            contentHeight: bodyCol.implicitHeight + 32
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            ColumnLayout {
                id: bodyCol
                x: 16; y: 16
                width: parent.width - 32
                spacing: 14

                // Appearance
                Card {
                    Layout.fillWidth: true
                    implicitHeight: appCol.implicitHeight + 24
                    ColumnLayout {
                        id: appCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 8
                        Label { text: "Appearance"; color: AppTheme.text; font.weight: Font.DemiBold }
                        SegmentedControl {
                            items: [
                                { "id": "system", "label": "System" },
                                { "id": "dark",   "label": "Dark" },
                                { "id": "light",  "label": "Light" }
                            ]
                            currentId: (root.store && root.store.settings["ui.theme"]) || AppTheme.mode
                            onSelected: function(id) {
                                AppTheme.mode = id
                                if (root.store) root.store.setSetting("ui.theme", id)
                            }
                        }
                    }
                }

                // Hardware
                Card {
                    Layout.fillWidth: true
                    implicitHeight: hwCol.implicitHeight + 24
                    ColumnLayout {
                        id: hwCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 6
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "Detected Hardware"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                            AppButton {
                                text: "Refresh"; flat: true
                                onClicked: if (root.store) root.store.refreshHardware(true)
                            }
                            AppButton {
                                text: "Copy"; flat: true
                                onClicked: if (root.store) root.store.copyText(JSON.stringify({
                                    "hardware": root.store.hardware,
                                    "recommendation": root.store.recommendation
                                }, null, 2), "Copied hardware report")
                            }
                        }
                        Repeater {
                            model: (root.store && root.store.hardware) ? [
                                ["CPU", (root.store.hardware.cpu_model || "—") + " (" + (root.store.hardware.logical_cores || 0) + "T)"],
                                ["RAM", AppTheme.bytes(root.store.hardware.ram_total) + " total · " + AppTheme.bytes(root.store.hardware.ram_available) + " free"],
                                ["GPUs", ((root.store.hardware.gpus || []).map(function(g) { return g.name }).join("; ")) || "none detected"],
                                ["Free Disk", "Models " + AppTheme.bytes(root.store.hardware.disk_free_models) + " · Runtimes " + AppTheme.bytes(root.store.hardware.disk_free_runtimes)]
                            ] : []
                            delegate: RowLayout {
                                required property var modelData
                                Layout.fillWidth: true
                                spacing: 8
                                Label { text: modelData[0]; color: AppTheme.textFaint; font.pixelSize: AppTheme.fontSmall; Layout.preferredWidth: 74 }
                                Label { text: modelData[1]; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall; elide: Text.ElideRight; Layout.fillWidth: true }
                            }
                        }
                        Label {
                            visible: !!(root.store && root.store.recommendation)
                            Layout.fillWidth: true
                            text: root.store && root.store.recommendation
                                ? "Recommended: " + String(root.store.recommendation.backend || "").toUpperCase() + " — " + (root.store.recommendation.reason || "")
                                : ""
                            color: AppTheme.accent
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: Text.WordWrap
                        }
                    }
                }

                // Hugging Face Keychain Token
                Card {
                    Layout.fillWidth: true
                    implicitHeight: hfCol.implicitHeight + 24
                    ColumnLayout {
                        id: hfCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "Hugging Face Token"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                            Tag {
                                text: root.hfConfigured ? "In OS Keychain" : "Not set"
                                tone: root.hfConfigured ? AppTheme.success : AppTheme.textFaint
                            }
                        }
                        Label {
                            Layout.fillWidth: true
                            text: "Stored securely in your OS keychain — never written to SQLite or logs. Unlocks gated repos."
                            color: AppTheme.textDim
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: Text.WordWrap
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            AppTextField {
                                id: hfTokenField
                                Layout.fillWidth: true
                                echoMode: TextInput.Password
                                placeholderText: "hf_…"
                            }
                            AppButton {
                                text: "Save"
                                primary: true
                                enabled: hfTokenField.text.trim() !== ""
                                onClicked: {
                                    root.api.put("/api/v1/hf/token", { "token": hfTokenField.text.trim() }, function(st) {
                                        if (st === 200) {
                                            hfTokenField.text = ""
                                            root.hfConfigured = true
                                            if (root.store) root.store.toast("Hugging Face token stored in keychain", "success")
                                        }
                                    })
                                }
                            }
                            AppButton {
                                visible: root.hfConfigured
                                text: "Remove"
                                danger: true
                                onClicked: {
                                    root.api.del("/api/v1/hf/token", function(st) {
                                        if (st === 200) {
                                            root.hfConfigured = false
                                            if (root.store) root.store.toast("Token removed from keychain", "info")
                                        }
                                    })
                                }
                            }
                        }
                    }
                }

                // Model directories
                Card {
                    Layout.fillWidth: true
                    implicitHeight: dirCol.implicitHeight + 24
                    ColumnLayout {
                        id: dirCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 8
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "Model Directories"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                            AppButton { text: "+ Add folder"; flat: true; onClicked: addDirDialog.open() }
                        }
                        Repeater {
                            model: root.directories
                            delegate: RowLayout {
                                required property var modelData
                                Layout.fillWidth: true
                                spacing: 8
                                Label {
                                    text: modelData.path || ""
                                    color: AppTheme.textDim
                                    font.family: "monospace"
                                    font.pixelSize: AppTheme.fontSmall
                                    elide: Text.ElideMiddle
                                    Layout.fillWidth: true
                                }
                                Tag { visible: !!modelData.managed; text: "managed"; tone: AppTheme.accent }
                                AppButton {
                                    visible: !modelData.managed
                                    text: "Remove"; flat: true
                                    onClicked: root.api.del("/api/v1/directories/" + modelData.id, function() {
                                        root.refreshExtras()
                                        if (root.store) root.store.scanModels()
                                    })
                                }
                            }
                        }
                    }
                }

                // Preferences & Experimental
                Card {
                    Layout.fillWidth: true
                    implicitHeight: prefCol.implicitHeight + 24
                    ColumnLayout {
                        id: prefCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 10
                        Label { text: "Behavior & Experimental"; color: AppTheme.text; font.weight: Font.DemiBold }

                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 2
                                Label { text: "Filter speculative draft picker"; color: AppTheme.text; font.pixelSize: AppTheme.fontBody }
                                Label { text: "Show only official sidecars (MTP / EAGLE3 / DFlash / DSpark) in Load Studio."; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                            }
                            AppSwitch {
                                checked: !root.store || (root.store.settings["load.filter_incompatible_drafts"] || "1") !== "0"
                                onToggled: if (root.store) root.store.setSetting("load.filter_incompatible_drafts", checked ? "1" : "0")
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 2
                                Label { text: "Experimental audio models (libmtmd)"; color: AppTheme.text; font.pixelSize: AppTheme.fontBody }
                                Label { text: "Unlock audio discovery tags and chat audio attachments."; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                            }
                            AppSwitch {
                                checked: !!(root.store && root.store.experimentalAudio)
                                onToggled: if (root.store) root.store.setSetting("experimental.audio_models", checked ? "1" : "0")
                            }
                        }
                    }
                }

                // About & Setup Wizard
                Card {
                    Layout.fillWidth: true
                    implicitHeight: aboutRow.implicitHeight + 20
                    RowLayout {
                        id: aboutRow
                        anchors.fill: parent
                        anchors.margins: 10
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Label {
                                text: "OpenInfer Studio " + (typeof appVersion !== "undefined" ? appVersion : "")
                                color: AppTheme.text
                                font.weight: Font.DemiBold
                            }
                            Label {
                                text: root.store && root.store.appStatus ? ("Data: " + (root.store.appStatus.data_dir || "")) : ""
                                color: AppTheme.textFaint
                                font.family: "monospace"
                                font.pixelSize: AppTheme.fontSmall
                                elide: Text.ElideMiddle
                                Layout.fillWidth: true
                            }
                        }
                        AppButton {
                            text: "Setup wizard"
                            flat: true
                            onClicked: {
                                root.close()
                                root.replayOnboarding()
                            }
                        }
                    }
                }
            }
        }
    }
}
