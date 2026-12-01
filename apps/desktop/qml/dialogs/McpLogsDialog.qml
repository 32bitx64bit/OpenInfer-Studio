import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Read-only redacted log viewer for an MCP server's stderr and connection log.
AppDialog {
    id: root
    property var api
    property var store
    property string serverId: ""
    property string serverName: ""
    property string logContent: ""

    title: "MCP Logs" + (serverName !== "" ? (" · " + serverName) : "")
    width: Math.min(620, parent ? parent.width - 48 : 620)

    function openFor(srv) {
        if (!srv) return
        serverId = srv.id || ""
        serverName = srv.name || ""
        logContent = "Loading…"
        open()
        refresh()
    }

    function refresh() {
        if (!root.api || !root.serverId) return
        root.api.get("/api/v1/mcp/servers/" + root.serverId + "/logs", function(st, data) {
            if (st === 200 && data) {
                root.logContent = data.log || "(no log output yet)"
            } else {
                root.logContent = "(failed to load logs)"
            }
        })
    }

    contentItem: ColumnLayout {
        spacing: 10
        implicitWidth: 572

        ScrollView {
            Layout.fillWidth: true
            Layout.preferredHeight: 300
            clip: true
            TextArea {
                readOnly: true
                selectByMouse: true
                wrapMode: TextArea.WrapAnywhere
                font.family: "monospace"
                font.pixelSize: AppTheme.fontSmall
                color: AppTheme.textDim
                text: root.logContent
                background: Rectangle {
                    color: AppTheme.surface
                    border.color: AppTheme.border
                    radius: AppTheme.radiusSmall
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            AppButton { text: "Refresh"; flat: true; onClicked: root.refresh() }
            AppButton {
                text: "Copy"
                flat: true
                onClicked: if (root.store) root.store.copyText(root.logContent, "Copied MCP logs")
            }
            Item { Layout.fillWidth: true }
            AppButton { text: "Close"; primary: true; onClicked: root.close() }
        }
    }
}
