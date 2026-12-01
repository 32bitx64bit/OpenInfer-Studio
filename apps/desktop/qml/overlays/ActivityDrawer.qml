import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Global Unified Activity Drawer: consolidates Downloads (with fixed /retry
// and /reorder), QuantLab jobs, and Image Studio workflow runs in one place.
Drawer {
    id: root
    property var store
    property var api

    edge: Qt.RightEdge
    y: 0
    width: Math.min(440, parent ? parent.width - 48 : 440)
    height: parent ? parent.height : 700
    modal: true
    Overlay.modal: Rectangle { color: AppTheme.overlay }

    background: Rectangle {
        color: AppTheme.bg
        border.color: AppTheme.border
    }

    property string filterTab: "all" // all | downloads | quant | media

    onOpened: {
        if (root.store) {
            root.store.refreshDownloads()
            root.store.refreshQuantJobs()
            root.store.refreshWorkflowRuns()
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
                spacing: 8
                AppIcon { name: "activity"; size: 16; color: AppTheme.accent }
                Label {
                    text: "Activity Queue"
                    color: AppTheme.text
                    font.pixelSize: AppTheme.fontTitle
                    font.weight: Font.DemiBold
                    Layout.fillWidth: true
                }
                AppButton {
                    text: "✕"
                    flat: true
                    onClicked: root.close()
                }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }
        }

        // Filter bar
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: AppTheme.content
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 14
                spacing: 6
                FilterChip { text: "All"; active: root.filterTab === "all"; onClicked: root.filterTab = "all" }
                FilterChip {
                    text: "Downloads (" + ((root.store && root.store.downloads) ? root.store.downloads.length : 0) + ")"
                    active: root.filterTab === "downloads"
                    onClicked: root.filterTab = "downloads"
                }
                FilterChip {
                    text: "Quant (" + ((root.store && root.store.quantJobs) ? root.store.quantJobs.length : 0) + ")"
                    active: root.filterTab === "quant"
                    onClicked: root.filterTab = "quant"
                }
                FilterChip {
                    text: "Studio"
                    active: root.filterTab === "media"
                    onClicked: root.filterTab = "media"
                }
                Item { Layout.fillWidth: true }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.borderSubtle }
        }

        // Feed
        Flickable {
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: width
            contentHeight: feedCol.implicitHeight + 28
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            ColumnLayout {
                id: feedCol
                x: 14; y: 14
                width: parent.width - 28
                spacing: 10

                // ---- Downloads section ----
                Label {
                    visible: (root.filterTab === "all" || root.filterTab === "downloads")
                        && root.store && root.store.downloads && root.store.downloads.length > 0
                    text: "DOWNLOADS"
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                    font.weight: Font.DemiBold
                    font.letterSpacing: 1
                }

                Repeater {
                    model: (root.filterTab === "all" || root.filterTab === "downloads") && root.store
                        ? (root.store.downloads || []) : []
                    delegate: Card {
                        required property var modelData
                        required property int index
                        readonly property var live: (root.store && root.store.liveDownloadProgress)
                            ? root.store.liveDownloadProgress[modelData.id] : null
                        readonly property double doneBytes: live ? live.done_bytes : (modelData.done_bytes || 0)
                        readonly property double totalBytes: (live && live.total_bytes) ? live.total_bytes : (modelData.total_bytes || 0)
                        Layout.fillWidth: true
                        implicitHeight: dlCol.implicitHeight + 20

                        ColumnLayout {
                            id: dlCol
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                StatusDot { state: modelData.state }
                                Label {
                                    text: modelData.label || modelData.repo || modelData.id
                                    color: AppTheme.text
                                    font.weight: Font.DemiBold
                                    elide: Text.ElideMiddle
                                    Layout.fillWidth: true
                                }
                                Tag { text: modelData.kind || "download"; tone: AppTheme.accent }
                            }

                            AppProgressBar {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 6
                                from: 0; to: 1
                                value: totalBytes > 0 ? Math.min(1, doneBytes / totalBytes) : 0
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                Label {
                                    text: {
                                        if (live && modelData.state === "active") {
                                            var eta = live.eta_seconds || 0
                                            return AppTheme.bytes(live.speed_bps) + "/s"
                                                + (eta > 0 ? " · ~" + Math.max(1, Math.round(eta / 60)) + "m left" : "")
                                        }
                                        return modelData.state || ""
                                    }
                                    color: AppTheme.textDim
                                    font.pixelSize: AppTheme.fontSmall
                                    font.family: "monospace"
                                }
                                Item { Layout.fillWidth: true }
                                Label {
                                    text: AppTheme.bytes(doneBytes) + " / " + AppTheme.bytes(totalBytes)
                                    color: AppTheme.textFaint
                                    font.pixelSize: AppTheme.fontSmall
                                    font.family: "monospace"
                                }
                            }

                            Label {
                                visible: !!(modelData.error && modelData.error !== "")
                                Layout.fillWidth: true
                                text: modelData.error || ""
                                color: AppTheme.danger
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                            }

                            // Per-file list (OS-safe basename)
                            Repeater {
                                model: modelData.files || []
                                delegate: RowLayout {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    Label {
                                        text: AppTheme.baseName(modelData.dest_path || modelData.path)
                                        color: AppTheme.textFaint
                                        font.family: "monospace"
                                        font.pixelSize: AppTheme.fontSmall
                                        elide: Text.ElideMiddle
                                        Layout.fillWidth: true
                                    }
                                    Label {
                                        text: modelData.state + " " + AppTheme.bytes(modelData.done_bytes)
                                        color: AppTheme.textFaint
                                        font.pixelSize: AppTheme.fontSmall
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                AppButton {
                                    visible: modelData.state === "queued" && index > 0
                                    text: "↑"
                                    flat: true
                                    onClicked: root.api.post("/api/v1/downloads/" + modelData.id + "/reorder", { "position": index - 1 }, function() {
                                        root.store.refreshDownloads()
                                    })
                                }
                                Item { Layout.fillWidth: true }
                                AppButton {
                                    visible: modelData.state === "active"
                                    text: "Pause"; flat: true
                                    onClicked: root.api.post("/api/v1/downloads/" + modelData.id + "/pause", {}, function() { root.store.refreshDownloads() })
                                }
                                AppButton {
                                    visible: modelData.state === "paused" || modelData.state === "canceled"
                                    text: "Resume"; flat: true
                                    onClicked: root.api.post("/api/v1/downloads/" + modelData.id + "/resume", {}, function() { root.store.refreshDownloads() })
                                }
                                AppButton {
                                    // Fixed: failed downloads call /retry (not /resume)
                                    visible: modelData.state === "failed"
                                    text: "Retry"; primary: true
                                    onClicked: root.api.post("/api/v1/downloads/" + modelData.id + "/retry", {}, function() { root.store.refreshDownloads() })
                                }
                                AppButton {
                                    visible: ["active", "queued", "paused"].indexOf(modelData.state) >= 0
                                    text: "Cancel"; flat: true
                                    onClicked: root.api.post("/api/v1/downloads/" + modelData.id + "/cancel", {}, function() { root.store.refreshDownloads() })
                                }
                                AppButton {
                                    text: "Remove"; flat: true
                                    onClicked: root.api.del("/api/v1/downloads/" + modelData.id, function() { root.store.refreshDownloads() })
                                }
                            }
                        }
                    }
                }

                // ---- QuantLab Jobs section ----
                Label {
                    visible: (root.filterTab === "all" || root.filterTab === "quant")
                        && root.store && root.store.quantJobs && root.store.quantJobs.length > 0
                    text: "QUANTLAB JOBS"
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                    font.weight: Font.DemiBold
                    font.letterSpacing: 1
                    Layout.topMargin: 6
                }

                Repeater {
                    model: (root.filterTab === "all" || root.filterTab === "quant") && root.store
                        ? (root.store.quantJobs || []).slice(0, 12) : []
                    delegate: Card {
                        required property var modelData
                        readonly property var live: (root.store && root.store.liveQuantProgress)
                            ? root.store.liveQuantProgress[modelData.id] : null
                        readonly property real pct: live && typeof live.progress === "number"
                            ? live.progress
                            : (modelData.progress_total > 0 ? modelData.progress_current / modelData.progress_total : (modelData.state === "complete" ? 1 : 0))
                        Layout.fillWidth: true
                        implicitHeight: qCol.implicitHeight + 18

                        ColumnLayout {
                            id: qCol
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 5

                            RowLayout {
                                Layout.fillWidth: true
                                StatusDot { state: modelData.state }
                                Label {
                                    text: (modelData.output_name || modelData.ftype || modelData.kind || "Quant job")
                                    color: AppTheme.text
                                    font.weight: Font.DemiBold
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                                Tag { text: modelData.state || ""; tone: AppTheme.stateColor(modelData.state) }
                            }

                            AppProgressBar {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 6
                                from: 0; to: 1
                                value: Math.max(0, Math.min(1, pct))
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                Label {
                                    text: (live && live.message) ? live.message : (modelData.progress_message || modelData.stage || modelData.kind || "")
                                    color: AppTheme.textDim
                                    font.pixelSize: AppTheme.fontSmall
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                                AppButton {
                                    visible: modelData.state === "running" || modelData.state === "queued"
                                    text: "Pause"; flat: true
                                    onClicked: root.api.post("/api/v1/quantize/jobs/" + modelData.id + "/pause", {}, function() { root.store.refreshQuantJobs() })
                                }
                                AppButton {
                                    visible: modelData.state === "paused"
                                    text: "Resume"; flat: true
                                    onClicked: root.api.post("/api/v1/quantize/jobs/" + modelData.id + "/resume", {}, function() { root.store.refreshQuantJobs() })
                                }
                            }
                        }
                    }
                }

                // ---- Workflow Runs section ----
                Label {
                    visible: (root.filterTab === "all" || root.filterTab === "media")
                        && root.store && root.store.workflowRuns && root.store.workflowRuns.length > 0
                    text: "IMAGE STUDIO RUNS"
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                    font.weight: Font.DemiBold
                    font.letterSpacing: 1
                    Layout.topMargin: 6
                }

                Repeater {
                    model: (root.filterTab === "all" || root.filterTab === "media") && root.store
                        ? (root.store.workflowRuns || []).slice(0, 8) : []
                    delegate: Card {
                        required property var modelData
                        Layout.fillWidth: true
                        implicitHeight: wRow.implicitHeight + 16
                        RowLayout {
                            id: wRow
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 8
                            StatusDot { state: modelData.state }
                            Label {
                                text: "Run " + String(modelData.id || "").substring(0, 8)
                                color: AppTheme.text
                                font.family: "monospace"
                                font.weight: Font.DemiBold
                            }
                            Label {
                                text: modelData.error ? modelData.error : (modelData.state || "")
                                color: modelData.error ? AppTheme.danger : AppTheme.textDim
                                font.pixelSize: AppTheme.fontSmall
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            AppButton {
                                visible: modelData.state === "running" || modelData.state === "queued"
                                text: "Cancel"; danger: true
                                onClicked: root.api.post("/api/v1/workflow/runs/" + modelData.id + "/cancel", {}, function() { root.store.refreshWorkflowRuns() })
                            }
                        }
                    }
                }

                EmptyState {
                    visible: (!root.store || ((root.store.downloads || []).length === 0
                        && (root.store.quantJobs || []).length === 0
                        && (root.store.workflowRuns || []).length === 0))
                    Layout.fillWidth: true
                    Layout.topMargin: 48
                    icon: "↓"
                    title: "No recent activity"
                    hint: "Downloads, QuantLab jobs, and Image Studio workflow runs appear here."
                }
            }
        }
    }
}
