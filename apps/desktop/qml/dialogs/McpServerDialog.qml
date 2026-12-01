import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Modal dialog for creating or editing a stdio or HTTP/SSE MCP server.
AppDialog {
    id: root
    property var api
    property var store

    property string editId: ""
    property string transport: "stdio"
    property string errText: ""
    property bool saving: false

    signal saved()

    title: editId === "" ? "Add MCP Server" : "Edit MCP Server"
    width: Math.min(540, parent ? parent.width - 48 : 540)
    closePolicy: Popup.CloseOnEscape

    function openCreate() {
        editId = ""
        transport = "stdio"
        errText = ""
        saving = false
        nameField.text = ""
        cmdField.text = ""
        argsArea.text = ""
        cwdField.text = ""
        urlField.text = ""
        envArea.text = ""
        headersArea.text = ""
        enabledSwitch.checked = true
        autoApproveSwitch.checked = false
        open()
        nameField.forceActiveFocus()
    }

    function openEdit(srv) {
        if (!srv) return
        editId = srv.id || ""
        transport = srv.transport === "http" ? "http" : "stdio"
        errText = ""
        saving = false
        nameField.text = srv.name || ""
        cmdField.text = srv.command || ""
        argsArea.text = (srv.args || []).join("\n")
        cwdField.text = srv.cwd || ""
        urlField.text = srv.url || ""
        envArea.text = formatMap(srv.env || {}, srv.secret_env_keys || [], "=")
        headersArea.text = formatMap(srv.headers || {}, srv.secret_header_keys || [], ": ")
        enabledSwitch.checked = !!srv.enabled
        autoApproveSwitch.checked = !!srv.auto_approve
        open()
    }

    function formatMap(plain, secretKeys, sep) {
        var lines = []
        for (var k in plain) {
            if (Object.prototype.hasOwnProperty.call(plain, k))
                lines.push(k + sep + plain[k])
        }
        for (var i = 0; i < secretKeys.length; i++) {
            lines.push(secretKeys[i] + sep + "__KEYCHAIN__")
        }
        lines.sort()
        return lines.join("\n")
    }

    function parseLines(raw) {
        var out = []
        var lines = String(raw || "").split(/\r?\n/)
        for (var i = 0; i < lines.length; i++) {
            var s = lines[i].trim()
            if (s !== "") out.push(s)
        }
        return out
    }

    function parseKV(raw, allowColon) {
        var map = {}
        var lines = String(raw || "").split(/\r?\n/)
        for (var i = 0; i < lines.length; i++) {
            var line = lines[i].trim()
            if (line === "" || line.indexOf("#") === 0) continue
            var idx = line.indexOf("=")
            if (allowColon) {
                var cidx = line.indexOf(":")
                if (cidx > 0 && (idx < 0 || cidx < idx)) idx = cidx
            }
            if (idx <= 0) continue
            var k = line.substring(0, idx).trim()
            var v = line.substring(idx + 1).trim()
            if (k !== "") map[k] = v
        }
        return map
    }

    function submit() {
        if (!root.api || root.saving) return
        root.errText = ""
        var nm = nameField.text.trim()
        if (nm === "") {
            root.errText = "Server name is required."
            return
        }
        var body = {
            "name": nm,
            "transport": root.transport,
            "enabled": enabledSwitch.checked,
            "auto_approve": autoApproveSwitch.checked
        }
        if (root.transport === "stdio") {
            if (cmdField.text.trim() === "") {
                root.errText = "Command executable is required for stdio servers."
                return
            }
            body.command = cmdField.text.trim()
            body.args = parseLines(argsArea.text)
            body.cwd = cwdField.text.trim()
            body.env = parseKV(envArea.text, false)
        } else {
            if (urlField.text.trim() === "") {
                root.errText = "Server URL is required for HTTP/SSE servers."
                return
            }
            body.url = urlField.text.trim()
            body.headers = parseKV(headersArea.text, true)
        }

        root.saving = true
        var done = function(st, data) {
            root.saving = false
            if (st === 200 || st === 201) {
                if (root.store) {
                    root.store.refreshMCPServers()
                    root.store.refreshTools()
                    root.store.toast((root.editId === "" ? "Added" : "Updated") + " MCP server " + nm, "success")
                }
                root.saved()
                root.close()
            } else {
                root.errText = (data && (data.detail || data.error)) || ("HTTP " + st)
            }
        }
        if (root.editId === "") root.api.post("/api/v1/mcp/servers", body, done)
        else root.api.put("/api/v1/mcp/servers/" + root.editId, body, done)
    }

    contentItem: ColumnLayout {
        spacing: 10
        implicitWidth: 492

        Label {
            visible: root.errText !== ""
            Layout.fillWidth: true
            text: root.errText
            color: AppTheme.danger
            font.pixelSize: AppTheme.fontSmall
            wrapMode: Text.WordWrap
        }

        FormField {
            Layout.fillWidth: true
            label: "Server name"
            hint: "Short identifier used to namespace tools (e.g. filesystem, github, fetch)."
            AppTextField {
                id: nameField
                width: parent.width
                placeholderText: "filesystem"
            }
        }

        FormField {
            Layout.fillWidth: true
            label: "Transport"
            SegmentedControl {
                width: parent.width
                items: [
                    { "id": "stdio", "label": "Stdio (Local Process)" },
                    { "id": "http",  "label": "HTTP / SSE (Remote)" }
                ]
                currentId: root.transport
                onSelected: function(id) { root.transport = id }
            }
        }

        // Stdio fields
        ColumnLayout {
            visible: root.transport === "stdio"
            Layout.fillWidth: true
            spacing: 8

            FormField {
                Layout.fillWidth: true
                label: "Command"
                hint: "Executable name in PATH or absolute path (no shell strings)."
                AppTextField {
                    id: cmdField
                    width: parent.width
                    placeholderText: "npx  (or uvx, python3, /path/to/server)"
                    font.family: "monospace"
                }
            }

            FormField {
                Layout.fillWidth: true
                label: "Arguments (one per line)"
                AppTextArea {
                    id: argsArea
                    width: parent.width
                    height: 68
                    font.family: "monospace"
                    placeholderText: "-y\n@modelcontextprotocol/server-filesystem\n/home/user/projects"
                }
            }

            FormField {
                Layout.fillWidth: true
                label: "Working directory (optional)"
                AppTextField {
                    id: cwdField
                    width: parent.width
                    placeholderText: "/path/to/working/dir"
                    font.family: "monospace"
                }
            }

            FormField {
                Layout.fillWidth: true
                label: "Environment variables (KEY=VALUE, one per line)"
                hint: "Keys containing TOKEN, KEY, SECRET, or AUTH are stored in your OS keychain — keep __KEYCHAIN__ to preserve an existing secret."
                AppTextArea {
                    id: envArea
                    width: parent.width
                    height: 64
                    font.family: "monospace"
                    placeholderText: "GITHUB_TOKEN=ghp_…"
                }
            }
        }

        // HTTP/SSE fields
        ColumnLayout {
            visible: root.transport === "http"
            Layout.fillWidth: true
            spacing: 8

            FormField {
                Layout.fillWidth: true
                label: "Server URL"
                hint: "Supports MCP Streamable HTTP (2025-03-26+) and legacy HTTP+SSE endpoints."
                AppTextField {
                    id: urlField
                    width: parent.width
                    placeholderText: "http://127.0.0.1:8080/mcp"
                    font.family: "monospace"
                }
            }

            FormField {
                Layout.fillWidth: true
                label: "HTTP Headers (Header: Value, one per line)"
                hint: "Authorization / API key headers are stored in your OS keychain."
                AppTextArea {
                    id: headersArea
                    width: parent.width
                    height: 68
                    font.family: "monospace"
                    placeholderText: "Authorization: Bearer …"
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 14
            AppSwitch { id: enabledSwitch; text: "Enabled"; checked: true }
            AppSwitch { id: autoApproveSwitch; text: "Auto-approve tools"; checked: false }
            Item { Layout.fillWidth: true }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.topMargin: 4
            Item { Layout.fillWidth: true }
            AppButton { text: "Cancel"; flat: true; onClicked: root.close() }
            AppButton {
                text: root.saving ? "Saving…" : (root.editId === "" ? "Add Server" : "Save Changes")
                primary: true
                enabled: !root.saving
                onClicked: root.submit()
            }
        }
    }
}
