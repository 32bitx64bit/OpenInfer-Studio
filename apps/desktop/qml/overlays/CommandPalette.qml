import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import ".."
import "../components"

// Global Command Palette (Ctrl+K): instant fuzzy jump across workspaces,
// models (Quick Load, Configure Load, Console, Unload, Quantize), and actions.
Popup {
    id: root
    property var store
    signal navigate(string workspace, string subtab)
    signal openLoadStudio(string modelId)
    signal openConsole(string modelId)
    signal openQuantize(string modelId)
    signal openActivity()
    signal openSettings()
    signal openToolsSettings()

    modal: true
    focus: true
    padding: 0
    width: Math.min(580, parent ? parent.width - 48 : 580)
    height: Math.min(440, parent ? parent.height - 96 : 440)
    x: parent ? Math.round((parent.width - width) / 2) : 0
    y: 64
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutside
    Overlay.modal: Rectangle { color: AppTheme.overlay }

    background: Rectangle {
        color: AppTheme.surface
        border.color: AppTheme.border
        radius: AppTheme.radius
    }

    property string query: ""
    property int selectedIndex: 0

    function openPalette() {
        query = ""
        searchInput.text = ""
        selectedIndex = 0
        open()
        searchInput.forceActiveFocus()
    }

    readonly property var items: {
        var q = String(root.query || "").trim().toLowerCase()
        var out = []
        function add(title, subtitle, tag, icon, action) {
            if (q !== "" && (title + " " + subtitle + " " + tag).toLowerCase().indexOf(q) < 0)
                return
            out.push({ "title": title, "subtitle": subtitle, "tag": tag, "icon": icon, "action": action })
        }

        // Workspaces
        add("Go to Chat", "Conversations, streaming, reasoning controls", "Ctrl+1", "chat", function() { root.navigate("chat", "") })
        add("Go to Models (Library)", "Local GGUF & diffusion models", "Ctrl+2", "models", function() { root.navigate("models", "library") })
        add("Go to Models (Hugging Face Hub)", "Search & build component download plans", "Hub", "search", function() { root.navigate("models", "hub") })
        add("Go to Image Studio", "Node-based stable-diffusion.cpp workflow graph", "Ctrl+3", "studio", function() { root.navigate("studio", "") })
        add("Go to QuantLab", "OpenInfer Dynamic (OID), classic quantize & HF convert", "Ctrl+4", "quant", function() { root.navigate("quantlab", "") })
        add("Go to Serve & Ops — OpenAI API", "Local endpoint, API key, HostIt bridge", "Ctrl+5", "ops", function() { root.navigate("ops", "api") })
        add("Go to Serve & Ops — Runtimes", "Install llama.cpp (b12600+ looped) & sd.cpp", "Runtimes", "ops", function() { root.navigate("ops", "runtimes") })
        add("Go to Serve & Ops — Diagnostics & Logs", "Live stream & redacted log tails", "Logs", "console", function() { root.navigate("ops", "logs") })

        // Global actions
        add("Open Activity Queue", "Downloads, quantization jobs & workflow runs", "Drawer", "activity", function() { root.openActivity() })
        add("Open Settings", "Appearance, hardware, HF token, directories", "Settings", "settings", function() { root.openSettings() })
        add("Configure Chat Tools & MCP Servers", "Built-in system tools, approval policy, stdio/HTTP MCP servers", "Tools", "tools", function() { root.openToolsSettings() })
        add("Rescan Model Library", "Refresh local GGUF & diffusion metadata", "Action", "refresh", function() { if (root.store) root.store.scanModels() })

        // Models
        var mdls = (root.store && root.store.models) ? root.store.models : []
        for (var i = 0; i < mdls.length; i++) {
            var m = mdls[i]
            if (!m) continue
            var mid = m.id
            var name = m.alias || m.id
            var st = root.store ? root.store.instanceState(mid) : ""
            var isLive = st === "ready" || st === "busy" || st === "loading" || st === "starting"
            var isLooped = root.store ? root.store.isLoopedModel(m) : false
            var badge = isLooped ? "Looped" : (m.quantization || m.architecture || "Model")

            ;(function(modelId, modelName, live) {
                add("Configure Load: " + modelName, "Open Load Studio with live memory estimator", badge, "sliders", function() {
                    root.openLoadStudio(modelId)
                })
                if (live) {
                    add("Open Console: " + modelName, "Inspect live slots & server logs", "Live", "console", function() {
                        root.openConsole(modelId)
                    })
                    add("Unload: " + modelName, "Stop managed inference process", "Stop", "stop", function() {
                        if (root.store) root.store.unloadModel(modelId)
                    })
                } else {
                    add("Quick Load: " + modelName, "Start with default / last-known-good preset", "Load", "play", function() {
                        if (root.store) root.store.quickLoadModel(modelId)
                    })
                }
            })(mid, name, isLive)
        }
        return out
    }

    function runSelected() {
        var list = root.items
        if (root.selectedIndex >= 0 && root.selectedIndex < list.length) {
            var fn = list[root.selectedIndex].action
            root.close()
            if (fn) fn()
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Search input header
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 48
            color: "transparent"
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 14
                anchors.rightMargin: 14
                spacing: 10
                AppIcon { name: "search"; size: 16; color: AppTheme.textDim }
                TextInput {
                    id: searchInput
                    Layout.fillWidth: true
                    color: AppTheme.text
                    font.pixelSize: AppTheme.fontBody
                    selectByMouse: true
                    onTextChanged: {
                        root.query = text
                        root.selectedIndex = 0
                    }
                    Keys.onDownPressed: {
                        if (root.items.length > 0)
                            root.selectedIndex = (root.selectedIndex + 1) % root.items.length
                    }
                    Keys.onUpPressed: {
                        if (root.items.length > 0)
                            root.selectedIndex = (root.selectedIndex - 1 + root.items.length) % root.items.length
                    }
                    Keys.onReturnPressed: root.runSelected()
                    Keys.onEnterPressed: root.runSelected()
                    Text {
                        visible: searchInput.text === ""
                        text: "Jump to workspace, load/configure a model, or run a command…"
                        color: AppTheme.textFaint
                        font.pixelSize: AppTheme.fontBody
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
                Tag { text: "ESC"; tone: AppTheme.textFaint }
            }
            Rectangle {
                anchors.bottom: parent.bottom
                width: parent.width; height: 1
                color: AppTheme.border
            }
        }

        // Results
        ListView {
            id: listView
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            topMargin: 6
            bottomMargin: 6
            model: root.items
            currentIndex: root.selectedIndex
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar {}

            delegate: Item {
                width: listView.width
                height: 46
                readonly property bool isCurrent: index === root.selectedIndex
                Rectangle {
                    anchors.fill: parent
                    anchors.leftMargin: 6
                    anchors.rightMargin: 6
                    anchors.topMargin: 1
                    anchors.bottomMargin: 1
                    radius: AppTheme.radiusSmall
                    color: isCurrent ? AppTheme.surfaceSelected
                         : rowHover.hovered ? AppTheme.surfaceHover : "transparent"
                    HoverHandler { id: rowHover; onHoveredChanged: if (hovered) root.selectedIndex = index }

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10
                        anchors.rightMargin: 10
                        spacing: 10
                        AppIcon {
                            name: modelData.icon || "chat"
                            size: 15
                            color: isCurrent ? AppTheme.accent : AppTheme.textDim
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 1
                            Label {
                                text: modelData.title
                                color: AppTheme.text
                                font.pixelSize: AppTheme.fontBody
                                font.weight: isCurrent ? Font.DemiBold : Font.Normal
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            Label {
                                text: modelData.subtitle
                                color: AppTheme.textFaint
                                font.pixelSize: AppTheme.fontSmall
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                        }
                        Tag {
                            text: modelData.tag
                            tone: modelData.tag === "Looped" ? AppTheme.loop
                                : modelData.tag === "Live" ? AppTheme.success : AppTheme.textDim
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            root.selectedIndex = index
                            root.runSelected()
                        }
                    }
                }
            }
        }
    }
}
