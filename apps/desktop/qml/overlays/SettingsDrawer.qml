import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import ".."
import "../components"
import "../dialogs"

// Global Settings Slide-Over Drawer: Appearance, Chat Tools & MCP Servers,
// Hardware Report, HF Keychain, Extra Model Directories, Load & Experimental
// options, About & Onboarding.
Drawer {
    id: root
    property var store
    property var api

    signal replayOnboarding()

    edge: Qt.RightEdge
    y: 0
    width: Math.min(580, parent ? parent.width - 48 : 580)
    height: parent ? parent.height : 700
    modal: true
    Overlay.modal: Rectangle { color: AppTheme.overlay }

    background: Rectangle {
        color: AppTheme.bg
        border.color: AppTheme.border
    }

    property var directories: []
    property bool hfConfigured: false
    property bool _scrollToTools: false

    function openToTools() {
        _scrollToTools = true
        open()
    }

    onOpened: {
        refreshExtras()
        if (_scrollToTools) {
            _scrollToTools = false
            Qt.callLater(function() {
                if (toolsCard) settingsFlick.contentY = Math.max(0, toolsCard.y - 8)
            })
        }
    }

    function refreshExtras() {
        if (!api) return
        api.get("/api/v1/directories", function(st, data) {
            if (st === 200) root.directories = (data && data.directories) || []
        })
        api.get("/api/v1/hf/token", function(st, data) {
            if (st === 200) root.hfConfigured = !!(data && data.configured)
        })
        if (root.store) {
            root.store.refreshTools()
            root.store.refreshMCPServers()
        }
    }

    function mcpStateColor(st) {
        if (st === "connected") return AppTheme.success
        if (st === "connecting") return AppTheme.info
        if (st === "error") return AppTheme.danger
        return AppTheme.textFaint
    }

    McpServerDialog {
        id: mcpServerDialog
        parent: Overlay.overlay
        api: root.api
        store: root.store
    }

    McpImportDialog {
        id: mcpImportDialog
        parent: Overlay.overlay
        api: root.api
        store: root.store
    }

    McpLogsDialog {
        id: mcpLogsDialog
        parent: Overlay.overlay
        api: root.api
        store: root.store
    }

    ConfirmDialog {
        id: deleteMcpDialog
        parent: Overlay.overlay
        property var targetSrv: null
        message: targetSrv ? ("Remove MCP server \"" + targetSrv.name + "\" and delete any stored keychain secrets?") : "Remove MCP server?"
        confirmText: "Remove"
        onConfirmed: if (targetSrv && root.api) {
            root.api.del("/api/v1/mcp/servers/" + targetSrv.id, function(st) {
                if (st === 200 && root.store) {
                    root.store.refreshMCPServers()
                    root.store.refreshTools()
                    root.store.toast("Removed MCP server", "info")
                }
            })
        }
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
            id: settingsFlick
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

                // Chat Tools & Built-in System Capabilities
                Card {
                    id: toolsCard
                    Layout.fillWidth: true
                    implicitHeight: toolsCol.implicitHeight + 24
                    ColumnLayout {
                        id: toolsCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 10

                        readonly property var tcfg: (root.store && root.store.toolsCatalog && root.store.toolsCatalog.config)
                            ? root.store.toolsCatalog.config
                            : ({ "enabled": false, "approval_mode": "ask", "allowed_roots": [], "command_timeout_sec": 30, "max_iterations": 10, "builtins": {} })
                        readonly property var groups: (root.store && root.store.toolsCatalog && root.store.toolsCatalog.builtin_groups)
                            ? root.store.toolsCatalog.builtin_groups : []

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            AppIcon { name: "tools"; size: 15; color: AppTheme.accent }
                            Label { text: "Chat Tools & Built-in Capabilities"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                            Tag {
                                text: toolsCol.tcfg.enabled ? (root.store.activeToolCount + " active") : "Disabled"
                                tone: toolsCol.tcfg.enabled ? AppTheme.success : AppTheme.textFaint
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 2
                                Label { text: "Enable tool calling & MCP in Chat"; color: AppTheme.text; font.pixelSize: AppTheme.fontBody }
                                Label {
                                    text: "Allows models to call enabled built-in system tools and connected MCP servers. Reload active models so --jinja is enabled."
                                    color: AppTheme.textDim
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }
                            }
                            AppSwitch {
                                checked: !!toolsCol.tcfg.enabled
                                onToggled: if (root.store) root.store.updateToolsConfig({ "enabled": checked })
                            }
                        }

                        ColumnLayout {
                            visible: !!toolsCol.tcfg.enabled
                            Layout.fillWidth: true
                            spacing: 10

                            Rectangle { Layout.fillWidth: true; Layout.preferredHeight: 1; color: AppTheme.borderSubtle }

                            // Approval policy
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                Label { text: "Tool Approval Mode"; color: AppTheme.text; font.pixelSize: AppTheme.fontSmall; font.weight: Font.Medium }
                                SegmentedControl {
                                    Layout.fillWidth: true
                                    items: [
                                        { "id": "ask",     "label": "Ask mutating" },
                                        { "id": "ask_all", "label": "Ask all" },
                                        { "id": "auto",    "label": "Auto-run" }
                                    ]
                                    currentId: toolsCol.tcfg.approval_mode || "ask"
                                    onSelected: function(id) {
                                        if (root.store) root.store.updateToolsConfig({ "approval_mode": id })
                                    }
                                }
                                Label {
                                    Layout.fillWidth: true
                                    text: (toolsCol.tcfg.approval_mode === "auto")
                                        ? "Caution: all enabled tools and MCP calls run immediately without confirmation."
                                        : (toolsCol.tcfg.approval_mode === "ask_all")
                                            ? "Every built-in and MCP tool call prompts for confirmation in Chat."
                                            : "Read-only built-ins run automatically; writes, commands, web fetch, and MCP tools prompt for confirmation."
                                    color: toolsCol.tcfg.approval_mode === "auto" ? AppTheme.warning : AppTheme.textFaint
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                            }

                            // Built-in tool category toggles
                            Label { text: "Built-in System Tools"; color: AppTheme.text; font.pixelSize: AppTheme.fontSmall; font.weight: Font.Medium }

                            Repeater {
                                model: toolsCol.groups
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    implicitHeight: grpRow.implicitHeight + 14
                                    radius: AppTheme.radiusSmall
                                    color: AppTheme.surface
                                    border.color: modelData.enabled ? Qt.alpha(modelData.dangerous ? AppTheme.warning : AppTheme.accent, 0.45) : AppTheme.borderSubtle

                                    RowLayout {
                                        id: grpRow
                                        anchors.fill: parent
                                        anchors.margins: 8
                                        spacing: 8

                                        ColumnLayout {
                                            Layout.fillWidth: true
                                            spacing: 3
                                            RowLayout {
                                                spacing: 6
                                                Label { text: modelData.label || modelData.id; color: AppTheme.text; font.weight: Font.Medium; font.pixelSize: AppTheme.fontBody }
                                                Tag { visible: !!modelData.dangerous; text: "System Access"; tone: AppTheme.warning }
                                            }
                                            Label {
                                                Layout.fillWidth: true
                                                text: modelData.description || ""
                                                color: AppTheme.textDim
                                                font.pixelSize: AppTheme.fontSmall
                                                wrapMode: Text.WordWrap
                                            }
                                            Label {
                                                Layout.fillWidth: true
                                                text: (modelData.tools || []).join(" · ")
                                                color: AppTheme.textFaint
                                                font.family: "monospace"
                                                font.pixelSize: 11
                                                wrapMode: Text.WordWrap
                                            }
                                        }

                                        AppSwitch {
                                            checked: !!modelData.enabled
                                            onToggled: {
                                                if (!root.store) return
                                                var patch = { "builtins": {} }
                                                patch.builtins[modelData.id] = checked
                                                root.store.updateToolsConfig(patch)
                                            }
                                        }
                                    }
                                }
                            }

                            // Optional allowed root directories sandbox
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                Label { text: "Allowed Directories (Optional Sandbox)"; color: AppTheme.text; font.pixelSize: AppTheme.fontSmall; font.weight: Font.Medium }
                                Label {
                                    Layout.fillWidth: true
                                    text: "One path per line. When set, built-in file tools and command working directories are restricted to these folders. Leave blank for unrestricted access."
                                    color: AppTheme.textFaint
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    AppTextArea {
                                        id: allowedRootsArea
                                        Layout.fillWidth: true
                                        Layout.preferredHeight: 54
                                        font.family: "monospace"
                                        font.pixelSize: AppTheme.fontSmall
                                        placeholderText: "/home/user/projects"
                                        text: (toolsCol.tcfg.allowed_roots || []).join("\n")
                                    }
                                    AppButton {
                                        text: "Save"
                                        onClicked: {
                                            if (!root.store) return
                                            var lines = allowedRootsArea.text.split(/\r?\n/).map(function(s){ return s.trim() }).filter(function(s){ return s !== "" })
                                            root.store.updateToolsConfig({ "allowed_roots": lines }, function(st) {
                                                if (st === 200) root.store.toast("Saved allowed directories", "success")
                                            })
                                        }
                                    }
                                }
                            }

                            // Limits: max rounds + command timeout
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 12
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 2
                                    Label { text: "Max tool rounds"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                                    AppSpinBox {
                                        from: 1; to: 50
                                        value: Number(toolsCol.tcfg.max_iterations || 10)
                                        onValueModified: if (root.store) root.store.updateToolsConfig({ "max_iterations": value })
                                    }
                                }
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 2
                                    Label { text: "Command timeout (s)"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                                    AppSpinBox {
                                        from: 5; to: 300; stepSize: 5
                                        value: Number(toolsCol.tcfg.command_timeout_sec || 30)
                                        onValueModified: if (root.store) root.store.updateToolsConfig({ "command_timeout_sec": value })
                                    }
                                }
                            }
                        }
                    }
                }

                // MCP Servers
                Card {
                    id: mcpCard
                    Layout.fillWidth: true
                    implicitHeight: mcpCol.implicitHeight + 24
                    ColumnLayout {
                        id: mcpCol
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            AppIcon { name: "plug"; size: 15; color: AppTheme.accent }
                            Label { text: "MCP Servers"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                            AppButton {
                                text: "Import mcp.json"
                                flat: true
                                onClicked: mcpImportDialog.openImport()
                            }
                            AppButton {
                                text: "+ Add"
                                primary: true
                                onClicked: mcpServerDialog.openCreate()
                            }
                        }

                        Label {
                            Layout.fillWidth: true
                            text: "Connect local stdio or remote HTTP/SSE Model Context Protocol servers to extend Chat with external tools."
                            color: AppTheme.textDim
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: Text.WordWrap
                        }

                        Label {
                            visible: !root.store || (root.store.mcpServers || []).length === 0
                            Layout.fillWidth: true
                            text: "No MCP servers configured yet. Click \"+ Add\" or \"Import mcp.json\" to connect one."
                            color: AppTheme.textFaint
                            font.italic: true
                            font.pixelSize: AppTheme.fontSmall
                            wrapMode: Text.WordWrap
                        }

                        Repeater {
                            model: (root.store && root.store.mcpServers) ? root.store.mcpServers : []
                            delegate: Rectangle {
                                required property var modelData
                                Layout.fillWidth: true
                                implicitHeight: srvCol.implicitHeight + 16
                                radius: AppTheme.radiusSmall
                                color: AppTheme.surface
                                border.color: modelData.state === "connected"
                                    ? Qt.alpha(AppTheme.success, 0.45)
                                    : modelData.state === "error"
                                        ? Qt.alpha(AppTheme.danger, 0.5)
                                        : AppTheme.borderSubtle

                                ColumnLayout {
                                    id: srvCol
                                    anchors.fill: parent
                                    anchors.margins: 8
                                    spacing: 6

                                    RowLayout {
                                        Layout.fillWidth: true
                                        spacing: 6
                                        Rectangle {
                                            Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 4
                                            color: root.mcpStateColor(modelData.state)
                                        }
                                        Label {
                                            text: modelData.name || "server"
                                            color: AppTheme.text
                                            font.weight: Font.DemiBold
                                            elide: Text.ElideRight
                                            Layout.fillWidth: true
                                        }
                                        Tag {
                                            text: String(modelData.transport || "stdio").toUpperCase()
                                            tone: AppTheme.textDim
                                        }
                                        Tag {
                                            text: modelData.state === "connected"
                                                ? ((modelData.tool_count || 0) + " tools")
                                                : (modelData.state || "disconnected")
                                            tone: root.mcpStateColor(modelData.state)
                                        }
                                        AppSwitch {
                                            checked: !!modelData.enabled
                                            onToggled: {
                                                if (!root.api) return
                                                var body = {
                                                    "name": modelData.name,
                                                    "transport": modelData.transport,
                                                    "command": modelData.command || "",
                                                    "args": modelData.args || [],
                                                    "cwd": modelData.cwd || "",
                                                    "url": modelData.url || "",
                                                    "enabled": checked,
                                                    "auto_approve": !!modelData.auto_approve
                                                }
                                                root.api.put("/api/v1/mcp/servers/" + modelData.id, body, function(st) {
                                                    if (st === 200) {
                                                        if (checked) root.api.post("/api/v1/mcp/servers/" + modelData.id + "/connect", {}, function() {})
                                                        if (root.store) { root.store.refreshMCPServers(); root.store.refreshTools() }
                                                    }
                                                })
                                            }
                                        }
                                    }

                                    Label {
                                        Layout.fillWidth: true
                                        text: modelData.transport === "http"
                                            ? (modelData.url || "")
                                            : ((modelData.command || "") + ((modelData.args && modelData.args.length > 0) ? (" " + modelData.args.join(" ")) : ""))
                                        color: AppTheme.textFaint
                                        font.family: "monospace"
                                        font.pixelSize: 11
                                        elide: Text.ElideMiddle
                                    }

                                    Label {
                                        visible: !!(modelData.error && modelData.error !== "")
                                        Layout.fillWidth: true
                                        text: modelData.error || ""
                                        color: AppTheme.danger
                                        font.pixelSize: AppTheme.fontSmall
                                        wrapMode: Text.WordWrap
                                    }

                                    RowLayout {
                                        Layout.fillWidth: true
                                        spacing: 4
                                        AppButton {
                                            text: modelData.state === "connected" ? "Disconnect" : "Connect"
                                            flat: true
                                            onClicked: {
                                                if (!root.api) return
                                                var ep = modelData.state === "connected" ? "/disconnect" : "/connect"
                                                root.api.post("/api/v1/mcp/servers/" + modelData.id + ep, {}, function(st, data) {
                                                    if (root.store) {
                                                        root.store.refreshMCPServers()
                                                        root.store.refreshTools()
                                                        if (data && data.ok === false && data.error)
                                                            root.store.toast("MCP connect failed: " + data.error, "error")
                                                    }
                                                })
                                            }
                                        }
                                        AppButton {
                                            text: "Edit"
                                            flat: true
                                            onClicked: mcpServerDialog.openEdit(modelData)
                                        }
                                        AppButton {
                                            text: "Logs"
                                            flat: true
                                            onClicked: mcpLogsDialog.openFor(modelData)
                                        }
                                        Item { Layout.fillWidth: true }
                                        AppButton {
                                            text: "Remove"
                                            flat: true
                                            danger: true
                                            onClicked: { deleteMcpDialog.targetSrv = modelData; deleteMcpDialog.open() }
                                        }
                                    }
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
