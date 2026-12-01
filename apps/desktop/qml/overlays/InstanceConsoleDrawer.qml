import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Global Instance Console Drawer: replaces the separate InstanceDetailPage route.
// Inspect PID, Port, Runtime, /slots activity, and live console output from ANY workspace.
Drawer {
    id: root
    property var store
    property var api
    property var events
    property string modelId: ""

    signal quantizeRequested(string modelId)

    edge: Qt.RightEdge
    y: 0
    width: Math.min(620, parent ? parent.width - 48 : 620)
    height: parent ? parent.height : 700
    modal: true
    Overlay.modal: Rectangle { color: AppTheme.overlay }

    background: Rectangle {
        color: AppTheme.bg
        border.color: AppTheme.border
    }

    property var instance: null
    property var activity: null
    property bool follow: true

    ListModel { id: consoleModel }

    function openFor(mid) {
        modelId = mid || ""
        consoleModel.clear()
        activity = null
        instance = (store && store.instancesByModel) ? (store.instancesByModel[modelId] || null) : null
        open()
        reloadStatus()
        reloadLogs()
    }

    function reloadStatus() {
        if (!modelId || !api) return
        instance = (store && store.instancesByModel) ? (store.instancesByModel[modelId] || null) : null
        api.get("/api/v1/models/" + modelId + "/activity", function(st, data) {
            if (st === 200) root.activity = (data && data.activity) || null
        })
    }

    function reloadLogs() {
        if (!modelId || !api) return
        api.get("/api/v1/models/" + modelId + "/logs", function(st, data) {
            if (st !== 200 || !data) return
            consoleModel.clear()
            var lines = String(data.log || "").split("\n")
            var start = Math.max(0, lines.length - 1500)
            for (var i = start; i < lines.length; i++) {
                if (i === lines.length - 1 && lines[i] === "") continue
                consoleModel.append({ "line": lines[i] })
            }
            if (root.follow && consoleModel.count > 0)
                consoleView.positionViewAtEnd()
        })
    }

    function uptime() {
        if (!instance || !instance.started_at) return "—"
        var s = Math.max(0, (Date.now() - Date.parse(instance.started_at)) / 1000)
        if (s < 60) return Math.floor(s) + "s"
        if (s < 3600) return Math.floor(s / 60) + "m " + Math.floor(s % 60) + "s"
        return Math.floor(s / 3600) + "h " + Math.floor((s % 3600) / 60) + "m"
    }

    Connections {
        target: root.events
        function onEventReceived(name, payload) {
            if (!root.opened || !payload || payload.model_id !== root.modelId) return
            if (name === "instance.activity") {
                root.activity = payload
            } else if (name === "instance.log") {
                var lines = payload.lines || []
                for (var i = 0; i < lines.length; i++) {
                    consoleModel.append({ "line": String(lines[i]) })
                    if (consoleModel.count > 2000) consoleModel.remove(0)
                }
                if (root.follow && consoleModel.count > 0)
                    consoleView.positionViewAtEnd()
            } else if (name === "instance.state_changed" || name === "instance.updated") {
                root.reloadStatus()
            }
        }
    }

    Timer {
        interval: 2000
        repeat: true
        running: root.opened && root.modelId !== ""
        onTriggered: root.reloadStatus()
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Header
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 54
            color: AppTheme.sidebar
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 12
                spacing: 8
                StatusDot { state: root.instance ? root.instance.state : "" }
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 1
                    Label {
                        text: root.instance ? (root.instance.model_alias || root.modelId) : root.modelId
                        color: AppTheme.text
                        font.pixelSize: AppTheme.fontTitle
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Label {
                        text: root.instance
                            ? ("PID " + (root.instance.pid || "—") + " · :" + (root.instance.port || "—") + " · " + (root.instance.runtime_id || "—"))
                            : "Unloaded"
                        color: AppTheme.textFaint
                        font.family: "monospace"
                        font.pixelSize: AppTheme.fontSmall
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                }
                AppButton {
                    text: "Quantize"
                    flat: true
                    onClicked: {
                        var mid = root.modelId
                        root.close()
                        root.quantizeRequested(mid)
                    }
                }
                AppButton { text: "✕"; flat: true; onClicked: root.close() }
            }
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }
        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 14
            spacing: 10

            // Telemetry grid
            Card {
                Layout.fillWidth: true
                implicitHeight: metaGrid.implicitHeight + 18
                GridLayout {
                    id: metaGrid
                    anchors.fill: parent
                    anchors.margins: 9
                    columns: 4
                    columnSpacing: 16
                    rowSpacing: 6
                    Repeater {
                        model: [
                            { "k": "State",    "v": root.instance ? root.instance.state : "unloaded" },
                            { "k": "Backend",  "v": root.instance ? (root.instance.backend || "—") : "—" },
                            { "k": "Uptime",   "v": root.uptime() },
                            { "k": "Speed",    "v": (root.activity && root.activity.busy)
                                ? AppTheme.tokensPerSec(root.activity.tokens_per_second) : "idle" }
                        ]
                        delegate: ColumnLayout {
                            required property var modelData
                            spacing: 1
                            Label { text: modelData.k; color: AppTheme.textFaint; font.pixelSize: AppTheme.fontSmall }
                            Label {
                                text: String(modelData.v)
                                color: modelData.k === "State" ? AppTheme.stateColor(String(modelData.v)) : AppTheme.text
                                font.family: "monospace"
                                font.weight: Font.DemiBold
                                font.pixelSize: AppTheme.fontSmall
                            }
                        }
                    }
                }
            }

            // Active /slots
            Card {
                visible: root.instance !== null
                Layout.fillWidth: true
                implicitHeight: slotCol.implicitHeight + 16
                ColumnLayout {
                    id: slotCol
                    anchors.fill: parent
                    anchors.margins: 8
                    spacing: 4
                    RowLayout {
                        Layout.fillWidth: true
                        Label { text: "Active /slots"; color: AppTheme.text; font.weight: Font.DemiBold; font.pixelSize: AppTheme.fontSmall }
                        Item { Layout.fillWidth: true }
                        Label {
                            text: (root.activity && root.activity.active_requests > 0)
                                ? (root.activity.active_requests + " active · " + root.activity.decoded_total + " tok")
                                : "No requests in flight"
                            color: (root.activity && root.activity.active_requests > 0) ? AppTheme.success : AppTheme.textFaint
                            font.family: "monospace"
                            font.pixelSize: AppTheme.fontSmall
                        }
                    }
                    Repeater {
                        model: (root.activity && root.activity.slots)
                            ? root.activity.slots.filter(function(s) { return s.processing }) : []
                        delegate: RowLayout {
                            required property var modelData
                            Layout.fillWidth: true
                            spacing: 8
                            Label { text: "slot " + modelData.id; color: AppTheme.accent; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                            Label { text: "prompt " + modelData.prompt_tokens + " · gen " + modelData.decoded; color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                            Item { Layout.fillWidth: true }
                            Label { text: AppTheme.tokensPerSec(modelData.tokens_per_second); color: AppTheme.success; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall }
                        }
                    }
                }
            }

            // Console stream
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 8
                    spacing: 6
                    RowLayout {
                        Layout.fillWidth: true
                        Label { text: "Live Output"; color: AppTheme.text; font.weight: Font.DemiBold; font.pixelSize: AppTheme.fontSmall }
                        Item { Layout.fillWidth: true }
                        FilterChip {
                            text: root.follow ? "Follow ON" : "Follow OFF"
                            active: root.follow
                            onClicked: root.follow = !root.follow
                        }
                        AppButton { text: "Clear"; flat: true; onClicked: consoleModel.clear() }
                        AppButton { text: "Refresh"; flat: true; onClicked: root.reloadLogs() }
                    }
                    ListView {
                        id: consoleView
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        model: consoleModel
                        boundsBehavior: Flickable.StopAtBounds
                        ScrollBar.vertical: ScrollBar {}
                        delegate: Label {
                            required property string line
                            width: consoleView.width - 10
                            text: line
                            color: AppTheme.textDim
                            font.family: "monospace"
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: Text.WrapAnywhere
                        }
                    }
                }
            }
        }
    }
}
