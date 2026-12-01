import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Modal dialog for importing standard mcp.json configurations
// (compatible with Claude Desktop, Cursor, and LM Studio mcpServers JSON).
AppDialog {
    id: root
    property var api
    property var store
    property string errText: ""
    property bool importing: false

    signal imported()

    title: "Import mcp.json"
    width: Math.min(540, parent ? parent.width - 48 : 540)

    function openImport() {
        errText = ""
        importing = false
        jsonArea.text = ""
        open()
        jsonArea.forceActiveFocus()
    }

    function submit() {
        if (!root.api || root.importing) return
        root.errText = ""
        var raw = jsonArea.text.trim()
        if (raw === "") {
            root.errText = "Paste an mcp.json object first."
            return
        }
        var parsed
        try { parsed = JSON.parse(raw) } catch (e) {
            root.errText = "Invalid JSON: " + e.message
            return
        }
        root.importing = true
        root.api.post("/api/v1/mcp/import", parsed, function(st, data) {
            root.importing = false
            if (st === 200) {
                if (root.store) {
                    root.store.refreshMCPServers()
                    root.store.refreshTools()
                    root.store.toast("Imported " + ((data && data.imported) || 0) + " MCP server(s)", "success")
                }
                root.imported()
                root.close()
            } else {
                root.errText = (data && (data.detail || data.error)) || ("HTTP " + st)
            }
        })
    }

    contentItem: ColumnLayout {
        spacing: 10
        implicitWidth: 492

        Label {
            Layout.fillWidth: true
            text: "Paste a standard mcp.json block. Sensitive environment variables and headers are automatically moved into your OS keychain."
            color: AppTheme.textDim
            font.pixelSize: AppTheme.fontSmall
            wrapMode: Text.WordWrap
        }

        Label {
            visible: root.errText !== ""
            Layout.fillWidth: true
            text: root.errText
            color: AppTheme.danger
            font.pixelSize: AppTheme.fontSmall
            wrapMode: Text.WordWrap
        }

        AppTextArea {
            id: jsonArea
            Layout.fillWidth: true
            Layout.preferredHeight: 220
            font.family: "monospace"
            font.pixelSize: AppTheme.fontSmall
            placeholderText: '{\n  "mcpServers": {\n    "filesystem": {\n      "command": "npx",\n      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]\n    }\n  }\n}'
        }

        RowLayout {
            Layout.fillWidth: true
            Item { Layout.fillWidth: true }
            AppButton { text: "Cancel"; flat: true; onClicked: root.close() }
            AppButton {
                text: root.importing ? "Importing…" : "Import Servers"
                primary: true
                enabled: !root.importing && jsonArea.text.trim() !== ""
                onClicked: root.submit()
            }
        }
    }
}
