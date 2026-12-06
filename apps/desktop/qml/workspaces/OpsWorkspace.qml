import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs
import ".."
import "../components"
import "../pages"

// Studio 2.0 Serve & Operate Workspace:
//   Tab 1: OpenAI-Compatible API Server & HostIt Bridge (dirty-protected form + cURL builder)
//   Tab 2: Runtimes (llama.cpp with b12600+ Looped badge + stable-diffusion.cpp)
//   Tab 3: Diagnostics & Logs (ListModel ring buffer — zero scroll resets, proper level chips)
Item {
    id: page
    property var store
    property var api
    property var events
    property string currentTab: "api" // api | runtimes | logs

    // ---- OpenAI API & HostIt state ----
    property bool srvRunning: false
    property var srvConfig: null
    property var srvRequests: []
    property bool keyVisible: false
    property int formPort: 1235
    property bool formAllowLan: false
    property string formCors: ""
    property bool formAutostart: false
    property bool formDirty: false
    property string apiSnippetTab: "chat"
    property var hostit: null
    property bool hostitEnabled: false
    property string hostitDomain: ""
    property string hostitError: ""

    // ---- Runtimes state ----
    property string rtKind: "llama" // llama | sd
    property var llamaReleases: []
    property var sdReleases: []
    property bool checkingLlama: false
    property bool checkingSD: false
    property string rtError: ""
    property string capsDialogTitle: ""
    property string capsDialogText: ""

    // ---- Logs state (proper ListModel ring buffer — fixes old JS array mutation bug!) ----
    property string logViewMode: "live" // live | files
    property var logFiles: []
    property string appLogDir: ""
    property string selectedLogFile: ""
    property string logFileContent: ""
    property bool logPaused: false
    property string logLevelFilter: "ALL"
    property string logSearchText: ""

    ListModel { id: liveLogModel }

    function reload() {
        reloadAPI()
        if (page.store) page.store.refreshRuntimes()
        reloadLogFiles()
    }

    function reloadAPI() {
        if (!page.api) return
        page.api.get("/api/v1/server", function(st, data) {
            if (st !== 200 || !data) return
            page.srvRunning = !!data.running
            page.srvConfig = data.config
            if (!page.formDirty && data.config) {
                page.formPort = data.config.port || 1235
                page.formAllowLan = !!data.config.allow_lan
                page.formCors = data.config.cors || ""
                page.formAutostart = !!data.config.autostart
            }
            if (page.store) page.store.serverStatus = data
        })
        page.api.get("/api/v1/server/requests", function(st, data) {
            if (st === 200) page.srvRequests = (data && data.requests) || []
        })
        page.api.get("/api/v1/hostit", function(st, data) {
            if (st !== 200 || !data) return
            page.hostit = data
            page.hostitEnabled = !!data.enabled
            page.hostitDomain = data.domain || ""
            page.hostitError = data.last_error || data.sync_error || ""
        })
    }

    function saveServerConfig() {
        page.api.put("/api/v1/server", {
            "port": page.formPort,
            "allow_lan": page.formAllowLan,
            "bind": page.formAllowLan ? "0.0.0.0" : "127.0.0.1",
            "cors": page.formCors,
            "autostart": page.formAutostart
        }, function(st, data) {
            if (st === 200) {
                page.formDirty = false
                page.reloadAPI()
                if (page.store) page.store.toast("API server settings saved", "success")
            } else if (page.store) {
                page.store.toast((data && (data.detail || data.error)) || "Failed to save", "error")
            }
        })
    }

    property string rtBackendFilter: ""

    function checkReleases(kind) {
        if (!page.api) return
        var backend = page.rtBackendFilter !== ""
            ? page.rtBackendFilter
            : ((page.store && page.store.recommendation && page.store.recommendation.backend) ? page.store.recommendation.backend : "")
        if (kind === "sd") {
            page.checkingSD = true; page.rtError = ""
            page.api.get("/api/v1/runtimes/releases?kind=diffusion" + (backend ? "&backend=" + backend : ""), function(st, data) {
                page.checkingSD = false
                if (st === 200) page.sdReleases = (data && data.releases) || []
                else page.rtError = (data && (data.detail || data.error)) || ("HTTP " + st)
            })
        } else {
            page.checkingLlama = true; page.rtError = ""
            page.api.get("/api/v1/runtimes/releases" + (backend ? "?backend=" + backend : ""), function(st, data) {
                page.checkingLlama = false
                if (st === 200) page.llamaReleases = (data && data.releases) || []
                else page.rtError = (data && (data.detail || data.error)) || ("HTTP " + st)
            })
        }
    }

    function installRelease(tag, asset, backend, kind) {
        var body = { "tag": tag, "asset": asset, "backend": backend }
        if (kind === "diffusion") body.kind = "diffusion"
        page.api.post("/api/v1/runtimes/install", body, function(st, data) {
            if (st === 202 || st === 200) {
                if (page.store) {
                    page.store.refreshDownloads()
                    page.store.toast("Queued runtime install: " + tag, "success")
                }
            } else {
                page.rtError = (data && (data.detail || data.error)) || ("HTTP " + st)
            }
        })
    }

    function reloadLogFiles() {
        if (!page.api) return
        page.api.get("/api/v1/logs/files", function(st, data) {
            if (st === 200 && data) {
                page.logFiles = data.files || []
                page.appLogDir = data.app_log_dir || ""
            }
        })
    }

    function tailLogFile(name) {
        page.selectedLogFile = name
        page.api.get("/api/v1/logs/tail?name=" + encodeURIComponent(name), function(st, data) {
            if (st === 200 && data) page.logFileContent = data.content || ""
        })
    }

    function filteredInstalledRuntimes() {
        var list = (page.store && page.store.runtimes) ? page.store.runtimes : []
        return list.filter(function(r) {
            var isSD = String(r.executable_path || "").toLowerCase().indexOf("sd-server") >= 0
                || String(r.id || "").toLowerCase().indexOf("sd") >= 0
            return page.rtKind === "sd" ? isSD : !isSD
        })
    }

    function curlSnippet() {
        var host = page.formAllowLan ? "0.0.0.0" : "127.0.0.1"
        var key = (page.srvConfig && page.srvConfig.api_key && page.keyVisible)
            ? page.srvConfig.api_key : "<API_KEY>"
        if (page.apiSnippetTab === "embed") {
            return "curl http://" + host + ":" + page.formPort + "/v1/embeddings \\\n"
                + "  -H \"Authorization: Bearer " + key + "\" \\\n"
                + "  -H \"Content-Type: application/json\" \\\n"
                + "  -d '{\"model\":\"<loaded-embedder>\",\"input\":\"Hello local embeddings\"}'"
        }
        if (page.apiSnippetTab === "responses") {
            return "curl http://" + host + ":" + page.formPort + "/v1/responses \\\n"
                + "  -H \"Authorization: Bearer " + key + "\" \\\n"
                + "  -H \"Content-Type: application/json\" \\\n"
                + "  -d '{\"model\":\"<loaded-model>\",\"reasoning\":{\"effort\":\"medium\"},\"input\":\"Explain looped transformers\"}'"
        }
        return "curl http://" + host + ":" + page.formPort + "/v1/chat/completions \\\n"
            + "  -H \"Authorization: Bearer " + key + "\" \\\n"
            + "  -H \"Content-Type: application/json\" \\\n"
            + "  -d '{\"model\":\"<loaded-model>\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}'"
    }

    Connections {
        target: page.events
        function onEventReceived(name, payload) {
            if (name === "log.entry" && !page.logPaused && payload) {
                liveLogModel.append({
                    "time": String(payload.time || "").substring(11, 19),
                    "source": String(payload.source || ""),
                    "level": String(payload.level || "INFO"),
                    "message": String(payload.message || "")
                })
                if (liveLogModel.count > 600) liveLogModel.remove(0)
            }
        }
    }

    FileDialog {
        id: importRuntimeDialog
        title: "Import llama-server binary or archive"
        nameFilters: ["Archives & Executables (*.zip *.tar.gz *.tgz *)", "All files (*)"]
        onAccepted: {
            var p = String(selectedFile).replace(/^file:\/\//, "")
            if (Qt.platform.os === "windows" && /^\/[A-Za-z]:/.test(p)) p = p.substring(1)
            page.api.post("/api/v1/runtimes/import", { "path": p }, function(st, data) {
                if (st === 200 || st === 201) {
                    if (page.store) {
                        page.store.refreshRuntimes()
                        page.store.toast("Imported custom runtime", "success")
                    }
                } else {
                    page.rtError = (data && (data.detail || data.error)) || "Import failed"
                }
            })
        }
    }

    AppDialog {
        id: capsDialog
        title: page.capsDialogTitle || "Runtime Capabilities"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: Math.min(680, page.width - 64)
        height: Math.min(540, page.height - 64)
        standardButtons: Dialog.Close
        ScrollView {
            width: capsDialog.availableWidth
            height: 420
            clip: true
            TextEdit {
                readOnly: true
                selectByMouse: true
                width: parent.width
                color: AppTheme.textDim
                font.family: "monospace"
                font.pixelSize: AppTheme.fontSmall
                wrapMode: TextEdit.WrapAnywhere
                text: page.capsDialogText
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Sub-tab bar
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 50
            color: AppTheme.content
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.borderSubtle }
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16; anchors.rightMargin: 16
                spacing: 8
                SegmentedControl {
                    items: [
                        { "id": "api",      "label": "OpenAI API & HostIt" },
                        { "id": "runtimes", "label": "Runtimes (llama & sd)" },
                        { "id": "logs",     "label": "Diagnostics & Logs" }
                    ]
                    currentId: page.currentTab
                    onSelected: function(id) { page.currentTab = id }
                }
                Item { Layout.fillWidth: true }
            }
        }

        // ==================== TAB 1: OPENAI API & HOSTIT ====================
        Flickable {
            visible: page.currentTab === "api"
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: width
            contentHeight: apiCol.implicitHeight + 32
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            ColumnLayout {
                id: apiCol
                x: 16; y: 16
                width: Math.min(1060, parent.width - 32)
                spacing: 14

                GridLayout {
                    Layout.fillWidth: true
                    columns: apiCol.width >= 760 ? 2 : 1
                    columnSpacing: 14
                    rowSpacing: 14

                    // Server control card
                    Card {
                        Layout.fillWidth: true
                        Layout.preferredWidth: apiCol.width >= 760 ? Math.floor((apiCol.width - 14) / 2) : apiCol.width
                        Layout.alignment: Qt.AlignTop
                        implicitHeight: srvBox.implicitHeight + 24
                        ColumnLayout {
                            id: srvBox
                            anchors.fill: parent
                            anchors.margins: 12
                            spacing: 10
                            RowLayout {
                                Layout.fillWidth: true
                                StatusDot { state: page.srvRunning ? "ready" : "" }
                                Label { text: page.srvRunning ? "OpenAI API Running" : "OpenAI API Stopped"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                AppButton {
                                    text: page.srvRunning ? "Stop" : "Start"
                                    primary: !page.srvRunning
                                    danger: page.srvRunning
                                    onClicked: page.api.post("/api/v1/server/" + (page.srvRunning ? "stop" : "start"), {}, function() { page.reloadAPI() })
                                }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 10
                                FormField {
                                    Layout.preferredWidth: 140
                                    label: "Port"
                                    AppSpinBox { from: 1024; to: 65535; editable: true; value: page.formPort; onValueModified: { page.formPort = value; page.formDirty = true } }
                                }
                                FormField {
                                    Layout.fillWidth: true
                                    label: "CORS Origin"
                                    AppTextField { width: parent.width; placeholderText: "* or http://localhost:3000"; text: page.formCors; onTextEdited: { page.formCors = text; page.formDirty = true } }
                                }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Allow LAN bind (0.0.0.0)"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: page.formAllowLan; onToggled: { page.formAllowLan = checked; page.formDirty = true } }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                Label { text: "Auto-start with Studio"; color: AppTheme.text; Layout.fillWidth: true }
                                AppSwitch { checked: page.formAutostart; onToggled: { page.formAutostart = checked; page.formDirty = true } }
                            }
                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6
                                Label { text: "API Key"; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                                Label {
                                    Layout.fillWidth: true
                                    text: (page.srvConfig && page.srvConfig.api_key)
                                        ? (page.keyVisible ? page.srvConfig.api_key : "••••••••••••••••••••") : "—"
                                    color: AppTheme.text
                                    font.family: "monospace"
                                    font.pixelSize: AppTheme.fontSmall
                                    elide: Text.ElideMiddle
                                }
                                AppButton { text: page.keyVisible ? "Hide" : "Show"; flat: true; onClicked: page.keyVisible = !page.keyVisible }
                                AppButton { text: "Copy"; flat: true; onClicked: if (page.store && page.srvConfig) page.store.copyText(page.srvConfig.api_key, "Copied API key") }
                                AppButton {
                                    text: "Rotate"; flat: true
                                    onClicked: page.api.post("/api/v1/server/regenerate-key", {}, function() { page.reloadAPI() })
                                }
                            }
                            RowLayout {
                                visible: page.formDirty
                                Layout.fillWidth: true
                                Item { Layout.fillWidth: true }
                                AppButton { text: "Revert"; flat: true; onClicked: { page.formDirty = false; page.reloadAPI() } }
                                AppButton { text: "Save settings"; primary: true; onClicked: page.saveServerConfig() }
                            }
                        }
                    }

                    // Snippets + HostIt card
                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.preferredWidth: apiCol.width >= 760 ? Math.floor((apiCol.width - 14) / 2) : apiCol.width
                        Layout.alignment: Qt.AlignTop
                        spacing: 12

                        Card {
                            Layout.fillWidth: true
                            implicitHeight: snipCol.implicitHeight + 24
                            ColumnLayout {
                                id: snipCol
                                anchors.fill: parent
                                anchors.margins: 12
                                spacing: 8
                                RowLayout {
                                    Layout.fillWidth: true
                                    Label { text: "Client Snippets"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                    FilterChip { text: "/chat"; active: page.apiSnippetTab === "chat"; onClicked: page.apiSnippetTab = "chat" }
                                    FilterChip { text: "/embed"; active: page.apiSnippetTab === "embed"; onClicked: page.apiSnippetTab = "embed" }
                                    FilterChip { text: "/responses"; active: page.apiSnippetTab === "responses"; onClicked: page.apiSnippetTab = "responses" }
                                }
                                Rectangle {
                                    Layout.fillWidth: true
                                    implicitHeight: snipTxt.implicitHeight + 16
                                    radius: AppTheme.radiusSmall
                                    color: AppTheme.bg
                                    border.color: AppTheme.borderSubtle
                                    TextEdit {
                                        id: snipTxt
                                        anchors.fill: parent
                                        anchors.margins: 8
                                        readOnly: true
                                        selectByMouse: true
                                        wrapMode: TextEdit.WrapAnywhere
                                        color: AppTheme.textDim
                                        font.family: "monospace"
                                        font.pixelSize: AppTheme.fontSmall
                                        text: page.curlSnippet()
                                    }
                                }
                                AppButton {
                                    text: "Copy cURL"
                                    flat: true
                                    onClicked: if (page.store) page.store.copyText(page.curlSnippet(), "Copied cURL snippet")
                                }
                            }
                        }

                        Card {
                            Layout.fillWidth: true
                            implicitHeight: hiCol.implicitHeight + 22
                            ColumnLayout {
                                id: hiCol
                                anchors.fill: parent
                                anchors.margins: 11
                                spacing: 6
                                RowLayout {
                                    Layout.fillWidth: true
                                    Label { text: "HostIt Tunnel Bridge"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                                    AppSwitch {
                                        checked: page.hostitEnabled
                                        onToggled: page.api.put("/api/v1/hostit", { "enabled": checked, "domain": page.hostitDomain }, function() { page.reloadAPI() })
                                    }
                                }
                                Label {
                                    Layout.fillWidth: true
                                    text: page.hostit && page.hostit.public_domain
                                        ? ("Public: https://" + page.hostit.public_domain + "/v1")
                                        : "Optionally expose your local OpenAI endpoint through a local HostIt agent."
                                    color: AppTheme.textDim
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                                Label {
                                    visible: page.hostitError !== ""
                                    Layout.fillWidth: true
                                    text: page.hostitError
                                    color: AppTheme.danger
                                    font.pixelSize: AppTheme.fontSmall
                                    wrapMode: Text.WordWrap
                                }
                            }
                        }
                    }
                }

                // Recent requests
                Card {
                    Layout.fillWidth: true
                    implicitHeight: reqBox.implicitHeight + 22
                    ColumnLayout {
                        id: reqBox
                        anchors.fill: parent
                        anchors.margins: 11
                        spacing: 6
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: "Recent API Requests"; color: AppTheme.text; font.weight: Font.DemiBold; Layout.fillWidth: true }
                            AppButton { text: "Refresh"; flat: true; onClicked: page.reloadAPI() }
                        }
                        Label {
                            visible: page.srvRequests.length === 0
                            text: "No requests logged yet."
                            color: AppTheme.textFaint
                            font.pixelSize: AppTheme.fontSmall
                        }
                        Repeater {
                            model: page.srvRequests.slice(0, 15)
                            delegate: RowLayout {
                                required property var modelData
                                Layout.fillWidth: true
                                spacing: 10
                                Label { text: modelData.method || "POST"; color: AppTheme.accent; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall; Layout.preferredWidth: 44 }
                                Label { text: modelData.path || ""; color: AppTheme.text; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall; Layout.fillWidth: true; elide: Text.ElideRight }
                                Label { text: modelData.model || ""; color: AppTheme.textDim; font.pixelSize: AppTheme.fontSmall }
                                Tag { text: String(modelData.status || 200); tone: (modelData.status || 200) < 400 ? AppTheme.success : AppTheme.danger }
                            }
                        }
                    }
                }
            }
        }

        // ==================== TAB 2: RUNTIMES ====================
        Flickable {
            visible: page.currentTab === "runtimes"
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: width
            contentHeight: rtCol.implicitHeight + 32
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            ColumnLayout {
                id: rtCol
                x: 16; y: 16
                width: Math.min(1060, parent.width - 32)
                spacing: 14

                // Hardware recommendation + Looped runtime note
                Card {
                    Layout.fillWidth: true
                    implicitHeight: recBanner.implicitHeight + 22
                    GridLayout {
                        id: recBanner
                        anchors.fill: parent
                        anchors.margins: 11
                        columns: width >= 760 ? 2 : 1
                        columnSpacing: 12
                        rowSpacing: 8
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 3
                            Label {
                                text: (page.store && page.store.recommendation)
                                    ? ("Recommended backend: " + String(page.store.recommendation.backend || "").toUpperCase())
                                    : "Manage llama.cpp & stable-diffusion.cpp builds"
                                color: AppTheme.accent
                                font.weight: Font.DemiBold
                            }
                            Label {
                                Layout.fillWidth: true
                                text: "For looped models (inkling2_loop / Ouro), install llama.cpp build b12600 or newer (includes PR #32694 & #32704 loop-scale fixes)."
                                color: AppTheme.textDim
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: Text.WordWrap
                            }
                        }
                        RowLayout {
                            Layout.alignment: recBanner.columns === 2 ? Qt.AlignRight | Qt.AlignVCenter : Qt.AlignLeft
                            spacing: 8
                            SegmentedControl {
                                items: [
                                    { "id": "llama", "label": "llama.cpp" },
                                    { "id": "sd",    "label": "stable-diffusion.cpp" }
                                ]
                                currentId: page.rtKind
                                onSelected: function(id) { page.rtKind = id }
                            }
                            AppButton { text: "Import…"; onClicked: importRuntimeDialog.open() }
                        }
                    }
                }

                Label { visible: page.rtError !== ""; text: page.rtError; color: AppTheme.danger; font.pixelSize: AppTheme.fontSmall }

                // Installed runtimes
                Label {
                    text: "INSTALLED BUILDS"
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                    font.weight: Font.DemiBold
                    font.letterSpacing: 1
                }

                Label {
                    visible: page.filteredInstalledRuntimes().length === 0
                    Layout.fillWidth: true
                    text: "No " + (page.rtKind === "sd" ? "stable-diffusion.cpp" : "llama.cpp") + " builds installed yet. Check official releases below or import a local build."
                    color: AppTheme.textFaint
                    font.pixelSize: AppTheme.fontSmall
                    wrapMode: Text.WordWrap
                }

                Repeater {
                    model: page.filteredInstalledRuntimes()
                    delegate: Card {
                        required property var modelData
                        Layout.fillWidth: true
                        implicitHeight: rRow.implicitHeight + 22
                        RowLayout {
                            id: rRow
                            anchors.fill: parent
                            anchors.margins: 11
                            spacing: 10
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 5
                                RowLayout {
                                    spacing: 8
                                    StatusDot { state: modelData.healthy ? "ready" : "failed" }
                                    Label { text: modelData.build || modelData.id; color: AppTheme.text; font.family: "monospace"; font.weight: Font.DemiBold }
                                    Tag { visible: !!modelData.preferred; text: "Preferred"; tone: AppTheme.success }
                                    Tag { text: String(modelData.backend || "cpu").toUpperCase(); tone: AppTheme.info }
                                    Tag {
                                        visible: !!modelData.supports_looped
                                        text: "Looped b12600+ ✓"
                                        tone: AppTheme.loop
                                    }
                                    Tag {
                                        visible: !!modelData.supports_engram_offload
                                        text: "Engram ✓"
                                        tone: AppTheme.info
                                    }
                                    Tag {
                                        visible: page.rtKind === "llama" && (modelData.build_number || 0) > 0 && !modelData.supports_looped
                                        text: "Legacy (< b12600)"
                                        tone: AppTheme.warning
                                    }
                                }
                                Label {
                                    text: (modelData.capabilities || []).slice(0, 8).join(" · ")
                                    color: AppTheme.textFaint
                                    font.family: "monospace"
                                    font.pixelSize: AppTheme.fontSmall
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }
                            }
                            AppButton {
                                visible: !modelData.preferred && page.rtKind === "llama"
                                text: "Set preferred"; flat: true
                                onClicked: page.api.post("/api/v1/runtimes/" + modelData.id + "/preferred", {}, function() { page.store.refreshRuntimes() })
                            }
                            AppButton {
                                text: "Caps"; flat: true
                                onClicked: page.api.get("/api/v1/runtimes/" + modelData.id + "/capabilities", function(st, data) {
                                    if (st === 200 && data) {
                                        page.capsDialogTitle = "Capabilities — " + (modelData.build || modelData.id)
                                        page.capsDialogText = (data.version_output || "") + "\n\n" + (data.help_output || JSON.stringify(data.capabilities || [], null, 2))
                                        capsDialog.open()
                                    }
                                })
                            }
                            AppButton {
                                text: "Verify"; flat: true
                                onClicked: page.api.post("/api/v1/runtimes/" + modelData.id + "/health", {}, function() {
                                    page.store.refreshRuntimes()
                                    page.store.toast("Verified runtime " + (modelData.build || modelData.id), "success")
                                })
                            }
                            AppButton {
                                text: "Remove"; danger: true
                                enabled: !(modelData.used_by_models && modelData.used_by_models.length > 0)
                                onClicked: page.api.del("/api/v1/runtimes/" + modelData.id, function() { page.store.refreshRuntimes() })
                            }
                        }
                    }
                }

                ReleaseList {
                    Layout.fillWidth: true
                    engineTitle: page.rtKind === "sd" ? "stable-diffusion.cpp" : "llama.cpp"
                    engineKind: page.rtKind === "sd" ? "diffusion" : ""
                    engineNote: page.rtKind === "sd"
                        ? "Required for Image Studio node-graph image & video generation."
                        : "Builds b12600+ support looped transformers (inkling2_loop / Ouro)."
                    checking: page.rtKind === "sd" ? page.checkingSD : page.checkingLlama
                    releases: page.rtKind === "sd" ? page.sdReleases : page.llamaReleases
                    errorText: page.rtError
                    onPageBackendFilterChanged: page.rtBackendFilter = pageBackendFilter
                    onCheck: page.checkReleases(page.rtKind)
                    onImportCustom: importRuntimeDialog.open()
                    onInstall: function(tag, asset, backend) {
                        page.installRelease(tag, asset, backend, page.rtKind === "sd" ? "diffusion" : "llm")
                    }
                }
            }
        }

        // ==================== TAB 3: DIAGNOSTICS & LOGS (Fixed!) ====================
        ColumnLayout {
            visible: page.currentTab === "logs"
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: 16
            spacing: 10

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                SegmentedControl {
                    items: [{ "id": "live", "label": "Live Stream" }, { "id": "files", "label": "Log Files" }]
                    currentId: page.logViewMode
                    onSelected: function(id) { page.logViewMode = id; if (id === "files") page.reloadLogFiles() }
                }

                // Proper level filter chips (replaces old blank "" dropdown item!)
                RowLayout {
                    visible: page.logViewMode === "live"
                    spacing: 4
                    Repeater {
                        model: ["ALL", "ERROR", "WARN", "INFO", "DEBUG"]
                        delegate: FilterChip {
                            required property string modelData
                            text: modelData
                            active: page.logLevelFilter === modelData
                            tone: modelData === "ERROR" ? AppTheme.danger : modelData === "WARN" ? AppTheme.warning : AppTheme.accent
                            onClicked: page.logLevelFilter = modelData
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                SearchField {
                    visible: page.logViewMode === "live"
                    Layout.preferredWidth: Math.min(220, Math.max(120, Math.round(page.width * 0.2)))
                    Layout.minimumWidth: 110
                    placeholderText: "Filter text or source…"
                    onTextChanged: page.logSearchText = text
                }
                AppButton {
                    visible: page.logViewMode === "live"
                    text: page.logPaused ? "Resume" : "Pause"
                    onClicked: page.logPaused = !page.logPaused
                }
                AppButton {
                    visible: page.logViewMode === "live"
                    text: "Clear"; flat: true
                    onClicked: liveLogModel.clear()
                }
                AppButton {
                    visible: page.logViewMode === "files"
                    text: "Open Log Folder"
                    onClicked: if (page.appLogDir) Qt.openUrlExternally(AppTheme.fileUrlForPath(page.appLogDir))
                }
            }

            // Live stream (ListModel ring buffer, proper Layout.preferredWidth)
            Card {
                visible: page.logViewMode === "live"
                Layout.fillWidth: true
                Layout.fillHeight: true
                ListView {
                    id: liveLogList
                    anchors.fill: parent
                    anchors.margins: 10
                    clip: true
                    spacing: 3
                    model: liveLogModel
                    boundsBehavior: Flickable.StopAtBounds
                    ScrollBar.vertical: ScrollBar {}

                    delegate: RowLayout {
                        required property string time
                        required property string source
                        required property string level
                        required property string message
                        readonly property bool matches: {
                            if (page.logLevelFilter !== "ALL" && level !== page.logLevelFilter) return false
                            var q = page.logSearchText.trim().toLowerCase()
                            if (q !== "" && message.toLowerCase().indexOf(q) < 0 && source.toLowerCase().indexOf(q) < 0) return false
                            return true
                        }
                        visible: matches
                        height: matches ? implicitHeight : 0
                        width: liveLogList.width - 8
                        spacing: 10

                        Label { text: time; color: AppTheme.textFaint; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall; Layout.preferredWidth: 68 }
                        Label { text: source; color: AppTheme.accent; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall; Layout.preferredWidth: 104; elide: Text.ElideRight }
                        Label {
                            text: level
                            color: level === "ERROR" ? AppTheme.danger : level === "WARN" ? AppTheme.warning : AppTheme.textDim
                            font.family: "monospace"; font.weight: Font.DemiBold; font.pixelSize: AppTheme.fontSmall
                            Layout.preferredWidth: 52
                        }
                        Label { text: message; color: AppTheme.textDim; font.family: "monospace"; font.pixelSize: AppTheme.fontSmall; Layout.fillWidth: true; elide: Text.ElideRight }
                    }
                }
            }

            // Log files split view
            RowLayout {
                visible: page.logViewMode === "files"
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 10

                Card {
                    Layout.preferredWidth: 260
                    Layout.fillHeight: true
                    ListView {
                        anchors.fill: parent
                        anchors.margins: 6
                        clip: true
                        model: page.logFiles
                        ScrollBar.vertical: ScrollBar {}
                        delegate: ItemDelegate {
                            required property var modelData
                            width: ListView.view.width
                            highlighted: page.selectedLogFile === modelData.name
                            text: modelData.name + " (" + AppTheme.bytes(modelData.size) + ")"
                            onClicked: page.tailLogFile(modelData.name)
                        }
                    }
                }
                Card {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 10
                        spacing: 6
                        RowLayout {
                            Layout.fillWidth: true
                            Label { text: page.selectedLogFile || "Select a log file"; color: AppTheme.text; font.family: "monospace"; Layout.fillWidth: true }
                            AppButton { text: "Refresh"; flat: true; enabled: page.selectedLogFile !== ""; onClicked: page.tailLogFile(page.selectedLogFile) }
                        }
                        ScrollView {
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            TextEdit {
                                readOnly: true
                                selectByMouse: true
                                width: parent.width
                                color: AppTheme.textDim
                                font.family: "monospace"
                                font.pixelSize: AppTheme.fontSmall
                                wrapMode: TextEdit.WrapAnywhere
                                text: page.logFileContent || "Pick a log file on the left to inspect its redacted tail."
                            }
                        }
                    }
                }
            }
        }
    }

    Component.onCompleted: reload()
}
