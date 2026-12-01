import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import "services"
import "components"
import "workspaces"
import "overlays"
import "pages"
import "dialogs"
import "."

// OpenInfer Studio 2.0 — Thin declarative shell.
//   - Persistent 48px Top Utility Bar (Breadcrumb · Ctrl+K Search · Instances · Activity · Settings)
//   - Slim 62px 5-Workspace Vector Icon Rail (Chat · Models · Studio · Quant · Ops)
//   - Centralized StudioStore (single reactive state hub — no per-page fetch storms)
//   - Persistent 30px Bottom Hardware & Runtime Status Strip
ApplicationWindow {
    id: window
    title: "OpenInfer Studio"
    width: 1360
    height: 840
    minimumWidth: 940
    minimumHeight: 560
    visible: true
    color: AppTheme.bg

    property string currentWorkspace: "chat" // chat | models | studio | quantlab | ops

    readonly property var workspaceTitles: ({
        "chat":     "Chat",
        "models":   "Models · Library & Hugging Face Hub",
        "studio":   "Image Studio · Node Graph",
        "quantlab": "QuantLab · OpenInfer Dynamic & Convert",
        "ops":      "Serve & Ops · API, Runtimes & Logs"
    })

    function goTo(ws, subtab) {
        currentWorkspace = ws
        if (ws === "models" && subtab && modelsWs) {
            modelsWs.mode = subtab
            if (subtab === "hub" && modelsWs.hubResults.length === 0) modelsWs.searchHub()
        }
        if (ws === "ops" && subtab && opsWs) {
            opsWs.currentTab = subtab
            if (subtab === "api") opsWs.reloadAPI()
        }
        if (ws === "studio" && studioWs) {
            if (typeof studioWs.loadLibrary === "function") studioWs.loadLibrary()
            if (typeof studioWs.loadWorkflows === "function") studioWs.loadWorkflows()
        }
        if (ws === "quantlab" && quantWs && quantWs.reload)
            quantWs.reload()
    }

    function toast(text, kind) {
        toastModel.append({ "text": String(text || ""), "kind": kind || "info" })
        toastTimer.restart()
    }

    Component.onCompleted: {
        AppTheme.applyPalette(window)
        store.reloadAll()
    }
    Connections {
        target: AppTheme
        function onModeChanged() { AppTheme.applyPalette(window) }
        function onDarkChanged() { AppTheme.applyPalette(window) }
    }

    // ---- Global Keyboard Shortcuts ----
    Shortcut { sequence: "Ctrl+K"; onActivated: commandPalette.openPalette() }
    Shortcut { sequence: "Ctrl+1"; onActivated: window.goTo("chat", "") }
    Shortcut { sequence: "Ctrl+2"; onActivated: window.goTo("models", "") }
    Shortcut { sequence: "Ctrl+3"; onActivated: window.goTo("studio", "") }
    Shortcut { sequence: "Ctrl+4"; onActivated: window.goTo("quantlab", "") }
    Shortcut { sequence: "Ctrl+5"; onActivated: window.goTo("ops", "") }
    Shortcut { sequence: "Ctrl+Shift+A"; onActivated: activityDrawer.open() }
    Shortcut { sequence: "Ctrl+Shift+M"; onActivated: instancesPopover.open() }
    Shortcut { sequence: "Ctrl+,"; onActivated: settingsDrawer.open() }

    // ---- Core Services & Centralized Reactive Store ----
    Api { id: api }
    Events { id: events }
    StudioStore {
        id: store
        api: api
        events: events
        onToastRequested: function(text, kind) { window.toast(text, kind) }
        onOnboardingRequested: onboardingDialog.openWizard()
        onOpenLoadStudioRequested: function(modelId) { loadStudioDrawer.openFor(modelId) }
        onOpenConsoleRequested: function(modelId) { consoleDrawer.openFor(modelId) }
        onOpenFailureRequested: function(modelId) { failureDialog.openFor(modelId) }
    }

    ListModel { id: toastModel }
    Timer {
        id: toastTimer
        interval: 4500
        onTriggered: if (toastModel.count > 0) toastModel.remove(0)
    }

    // ==================== MAIN WINDOW CHROME ====================
    // Explicit top / bottom / body anchors guarantee that no workspace can
    // ever clip, squish, or push the top utility bar, icon rail, or status bar.
    Item {
        anchors.fill: parent

        // -------- 1. PERSISTENT TOP UTILITY BAR (48px) --------
        Rectangle {
            id: topBar
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: parent.right
            height: 48
            clip: true
            color: AppTheme.sidebar
            Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: AppTheme.border }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 10

                // Brand + Breadcrumb
                RowLayout {
                    spacing: 8
                    Layout.alignment: Qt.AlignVCenter
                    Rectangle {
                        Layout.preferredWidth: 28; Layout.preferredHeight: 28; radius: 7
                        color: AppTheme.accent
                        Text {
                            anchors.centerIn: parent
                            text: "OI"
                            color: AppTheme.onAccent
                            font.pixelSize: AppTheme.fontSmall
                            font.weight: Font.Bold
                        }
                    }
                    Label {
                        text: "OpenInfer Studio"
                        color: AppTheme.text
                        font.pixelSize: AppTheme.fontTitle
                        font.weight: Font.DemiBold
                    }
                    Label {
                        visible: window.width >= 1060
                        text: "/"
                        color: AppTheme.border
                    }
                    Label {
                        visible: window.width >= 1060
                        text: window.workspaceTitles[window.currentWorkspace] || window.currentWorkspace
                        color: AppTheme.textDim
                        font.pixelSize: AppTheme.fontSmall
                        elide: Text.ElideRight
                        Layout.maximumWidth: Math.min(260, Math.max(90, window.width - 840))
                    }
                }

                Item { Layout.fillWidth: true }

                // Center: Command Palette trigger button
                Rectangle {
                    Layout.preferredWidth: Math.min(340, Math.max(170, Math.round(window.width * 0.23)))
                    Layout.minimumWidth: 160
                    Layout.preferredHeight: 32
                    Layout.alignment: Qt.AlignVCenter
                    radius: AppTheme.radiusSmall + 2
                    color: cmdHover.hovered ? AppTheme.surfaceHover : AppTheme.surface
                    border.color: AppTheme.border
                    HoverHandler { id: cmdHover }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: commandPalette.openPalette() }

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10; anchors.rightMargin: 8
                        spacing: 8
                        AppIcon { name: "search"; size: 14; color: AppTheme.textFaint }
                        Label {
                            text: "Search models, commands…"
                            color: AppTheme.textFaint
                            font.pixelSize: AppTheme.fontSmall
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Rectangle {
                            implicitWidth: kbdTxt.implicitWidth + 10
                            implicitHeight: 20
                            radius: 4
                            color: AppTheme.bg
                            border.color: AppTheme.borderSubtle
                            Text {
                                id: kbdTxt
                                anchors.centerIn: parent
                                text: "Ctrl+K"
                                color: AppTheme.textFaint
                                font.family: "monospace"
                                font.pixelSize: 11
                            }
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                // Right: Persistent Instances Popover + Activity Queue + Settings
                RowLayout {
                    spacing: 8
                    Layout.alignment: Qt.AlignVCenter

                    // Active Instances Popover trigger
                    Rectangle {
                        id: instTrigger
                        implicitWidth: instTrigRow.implicitWidth + 18
                        implicitHeight: 32
                        radius: AppTheme.radiusSmall + 2
                        color: instHover.hovered ? AppTheme.surfaceHover : AppTheme.surface
                        border.color: store.activeInstanceCount > 0 ? Qt.alpha(AppTheme.success, 0.5) : AppTheme.border
                        HoverHandler { id: instHover }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                if (instancesPopover.visible) instancesPopover.close()
                                else {
                                    instancesPopover.x = Math.max(12, window.width - instancesPopover.width - 14)
                                    instancesPopover.y = 54
                                    instancesPopover.open()
                                }
                            }
                        }
                        RowLayout {
                            id: instTrigRow
                            anchors.centerIn: parent
                            spacing: 6
                            Rectangle {
                                Layout.preferredWidth: 8; Layout.preferredHeight: 8; radius: 4
                                color: store.anyInstanceBusy ? AppTheme.success
                                     : store.activeInstanceCount > 0 ? AppTheme.accent : AppTheme.textFaint
                            }
                            Label {
                                text: store.activeInstanceCount + " Running"
                                color: AppTheme.text
                                font.pixelSize: AppTheme.fontSmall
                                font.weight: Font.Medium
                            }
                            AppIcon { name: "chevron-down"; size: 12; color: AppTheme.textFaint }
                        }
                    }

                    // Unified Activity Queue trigger
                    Rectangle {
                        implicitWidth: actTrigRow.implicitWidth + 18
                        implicitHeight: 32
                        radius: AppTheme.radiusSmall + 2
                        color: actHover.hovered ? AppTheme.surfaceHover : AppTheme.surface
                        border.color: store.activeActivityCount > 0 ? Qt.alpha(AppTheme.accent, 0.55) : AppTheme.border
                        HoverHandler { id: actHover }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: activityDrawer.open() }
                        RowLayout {
                            id: actTrigRow
                            anchors.centerIn: parent
                            spacing: 6
                            AppIcon { name: "activity"; size: 14; color: store.activeActivityCount > 0 ? AppTheme.accent : AppTheme.textDim }
                            Label { text: "Activity"; color: AppTheme.text; font.pixelSize: AppTheme.fontSmall; font.weight: Font.Medium }
                            Tag {
                                visible: store.activeActivityCount > 0
                                text: String(store.activeActivityCount)
                                tone: AppTheme.accent
                            }
                        }
                    }

                    // Settings icon button
                    Rectangle {
                        Layout.preferredWidth: 32; Layout.preferredHeight: 32
                        radius: AppTheme.radiusSmall + 2
                        color: setHover.hovered ? AppTheme.surfaceHover : AppTheme.surface
                        border.color: AppTheme.border
                        HoverHandler { id: setHover }
                        ToolTip.visible: setHover.hovered
                        ToolTip.delay: 400
                        ToolTip.text: "Settings (Ctrl+,)"
                        AppIcon { anchors.centerIn: parent; name: "settings"; size: 15; color: AppTheme.textDim }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: settingsDrawer.open() }
                    }
                }
            }
        }

        // -------- 3. PERSISTENT BOTTOM HARDWARE & RUNTIME STATUS STRIP (32px) --------
        Rectangle {
            id: statusBar
            anchors.bottom: parent.bottom
            anchors.left: parent.left
            anchors.right: parent.right
            height: 32
            clip: true
            color: AppTheme.sidebar
            Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: AppTheme.border }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 14

                // Hardware summary
                Label {
                    Layout.alignment: Qt.AlignVCenter
                    Layout.maximumWidth: Math.max(180, Math.round(window.width * 0.42))
                    elide: Text.ElideRight
                    text: store.totalVramBytes > 0
                        ? ("VRAM " + AppTheme.bytes(store.totalVramBytes) + " · RAM " + AppTheme.bytes(store.usedRamBytes) + " / " + AppTheme.bytes(store.totalRamBytes))
                        : ("RAM " + AppTheme.bytes(store.usedRamBytes) + " / " + AppTheme.bytes(store.totalRamBytes))
                    color: AppTheme.textDim
                    font.family: "monospace"
                    font.pixelSize: AppTheme.fontSmall
                }

                // Active preferred runtime pill (with Looped status!)
                Item {
                    visible: store.preferredRuntime !== null
                    Layout.alignment: Qt.AlignVCenter
                    Layout.preferredWidth: Math.min(rtPillRow.implicitWidth, Math.max(120, Math.round(window.width * 0.32)))
                    Layout.preferredHeight: 24
                    RowLayout {
                        id: rtPillRow
                        anchors.fill: parent
                        spacing: 6
                        Rectangle {
                            Layout.alignment: Qt.AlignVCenter
                            Layout.preferredWidth: 7; Layout.preferredHeight: 7; radius: 4
                            color: store.preferredRuntime && store.preferredRuntime.supports_looped ? AppTheme.loop : AppTheme.accent
                        }
                        Label {
                            Layout.alignment: Qt.AlignVCenter
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            text: store.preferredRuntime
                                ? ("llama.cpp " + (store.preferredRuntime.build || store.preferredRuntime.id)
                                   + " · " + String(store.preferredRuntime.backend || "cpu").toUpperCase()
                                   + (store.preferredRuntime.supports_looped ? " · Looped OK" : ""))
                                : ""
                            color: AppTheme.textDim
                            font.family: "monospace"
                            font.pixelSize: AppTheme.fontSmall
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: window.goTo("ops", "runtimes")
                    }
                }

                Item { Layout.fillWidth: true }

                // Public API status
                Item {
                    Layout.alignment: Qt.AlignVCenter
                    Layout.preferredWidth: apiPillRow.implicitWidth
                    Layout.preferredHeight: 24
                    RowLayout {
                        id: apiPillRow
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 6
                        Rectangle {
                            Layout.alignment: Qt.AlignVCenter
                            Layout.preferredWidth: 7; Layout.preferredHeight: 7; radius: 4
                            color: (store.serverStatus && store.serverStatus.running) ? AppTheme.success : AppTheme.textFaint
                        }
                        Label {
                            Layout.alignment: Qt.AlignVCenter
                            text: (store.serverStatus && store.serverStatus.running && store.serverStatus.config)
                                ? ("API :" + store.serverStatus.config.port) : "API Off"
                            color: AppTheme.textDim
                            font.family: "monospace"
                            font.pixelSize: AppTheme.fontSmall
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: window.goTo("ops", "api")
                    }
                }

                Label {
                    Layout.alignment: Qt.AlignVCenter
                    text: "|"
                    color: AppTheme.border
                }

                // Core WebSocket status
                RowLayout {
                    Layout.alignment: Qt.AlignVCenter
                    spacing: 6
                    Rectangle {
                        Layout.alignment: Qt.AlignVCenter
                        Layout.preferredWidth: 7; Layout.preferredHeight: 7; radius: 4
                        color: events.connected ? AppTheme.success : AppTheme.danger
                    }
                    Label {
                        Layout.alignment: Qt.AlignVCenter
                        text: events.connected ? "Core WS" : "Offline"
                        color: events.connected ? AppTheme.textDim : AppTheme.danger
                        font.pixelSize: AppTheme.fontSmall
                    }
                }
            }
        }

        // -------- 2. BODY: SLIM 5-WORKSPACE ICON RAIL + WORKSPACE HOST --------
        Item {
            id: bodyContainer
            anchors.top: topBar.bottom
            anchors.bottom: statusBar.top
            anchors.left: parent.left
            anchors.right: parent.right
            clip: true

            // Slim 64px Icon Rail
            Rectangle {
                id: iconRail
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.left: parent.left
                width: 64
                clip: true
                color: AppTheme.sidebar
                Rectangle { anchors.right: parent.right; width: 1; height: parent.height; color: AppTheme.border }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.topMargin: 10
                    anchors.bottomMargin: 10
                    anchors.leftMargin: 6
                    anchors.rightMargin: 7
                    spacing: 6

                    Repeater {
                        model: [
                            { "id": "chat",     "label": "Chat",   "icon": "chat",   "tip": "Chat (Ctrl+1)" },
                            { "id": "models",   "label": "Models", "icon": "models", "tip": "Models & HF Hub (Ctrl+2)" },
                            { "id": "studio",   "label": "Studio", "icon": "studio", "tip": "Image Studio Graph (Ctrl+3)" },
                            { "id": "quantlab", "label": "Quant",  "icon": "quant",  "tip": "QuantLab & OID (Ctrl+4)" },
                            { "id": "ops",      "label": "Ops",    "icon": "ops",    "tip": "Serve, Runtimes & Logs (Ctrl+5)" }
                        ]
                        delegate: Rectangle {
                            required property var modelData
                            readonly property bool active: window.currentWorkspace === modelData.id
                            Layout.fillWidth: true
                            Layout.preferredHeight: 50
                            radius: AppTheme.radius
                            color: active ? AppTheme.surfaceSelected
                                 : railHover.hovered ? AppTheme.surfaceHover : "transparent"
                            border.color: active ? Qt.alpha(AppTheme.accent, 0.35) : "transparent"
                            Behavior on color { ColorAnimation { duration: AppTheme.motionFast } }

                            HoverHandler { id: railHover }
                            ToolTip.visible: railHover.hovered
                            ToolTip.delay: 400
                            ToolTip.text: modelData.tip

                            // Active indicator bar
                            Rectangle {
                                visible: active
                                width: 3; height: 22; radius: 2
                                anchors.left: parent.left
                                anchors.leftMargin: 2
                                anchors.verticalCenter: parent.verticalCenter
                                color: AppTheme.accent
                            }

                            Column {
                                anchors.centerIn: parent
                                spacing: 3
                                AppIcon {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    name: modelData.icon
                                    size: 16
                                    color: active ? AppTheme.accent : AppTheme.textDim
                                }
                                Text {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: modelData.label
                                    color: active ? AppTheme.accent : AppTheme.textDim
                                    font.pixelSize: 11
                                    font.weight: active ? Font.DemiBold : Font.Normal
                                }
                            }

                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: window.goTo(modelData.id, "")
                            }
                        }
                    }

                    Item { Layout.fillHeight: true }
                }
            }

            // Workspace Host (strictly bounded between iconRail and right edge)
            Item {
                id: workspaceHost
                anchors.top: parent.top
                anchors.bottom: parent.bottom
                anchors.left: iconRail.right
                anchors.right: parent.right
                clip: true

                ChatWorkspace {
                    id: chatWs
                    anchors.fill: parent
                    visible: window.currentWorkspace === "chat"
                    store: store
                    api: api
                    events: events
                    onOpenModels: window.goTo("models", "hub")
                    onConfigureModel: function(mid) { loadStudioDrawer.openFor(mid) }
                    onOpenConsole: function(mid) { consoleDrawer.openFor(mid) }
                    onOpenToolsSettings: settingsDrawer.openToTools()
                }

                ModelsWorkspace {
                    id: modelsWs
                    anchors.fill: parent
                    visible: window.currentWorkspace === "models"
                    store: store
                    api: api
                    events: events
                    onConfigureModel: function(mid) { loadStudioDrawer.openFor(mid) }
                    onOpenConsole: function(mid) { consoleDrawer.openFor(mid) }
                    onOpenFailure: function(mid) { failureDialog.openFor(mid) }
                    onQuantizeModel: function(mid) {
                        quantWs.prefillModel(mid)
                        window.goTo("quantlab", "")
                    }
                    onOpenImageStudio: function(mid) {
                        studioWs.preferredModelId = mid
                        window.goTo("studio", "")
                    }
                }

                GraphPage {
                    id: studioWs
                    anchors.fill: parent
                    visible: window.currentWorkspace === "studio"
                    api: api
                    events: events
                }

                QuantLabWorkspace {
                    id: quantWs
                    anchors.fill: parent
                    visible: window.currentWorkspace === "quantlab"
                    store: store
                    api: api
                    events: events
                }

                OpsWorkspace {
                    id: opsWs
                    anchors.fill: parent
                    visible: window.currentWorkspace === "ops"
                    store: store
                    api: api
                    events: events
                }
            }
        }
    }

    // ==================== GLOBAL OVERLAYS & DRAWERS ====================

    CommandPalette {
        id: commandPalette
        parent: Overlay.overlay
        store: store
        onNavigate: function(ws, sub) { window.goTo(ws, sub) }
        onOpenLoadStudio: function(mid) { loadStudioDrawer.openFor(mid) }
        onOpenConsole: function(mid) { consoleDrawer.openFor(mid) }
        onOpenQuantize: function(mid) { quantWs.prefillModel(mid); window.goTo("quantlab", "") }
        onOpenActivity: activityDrawer.open()
        onOpenSettings: settingsDrawer.open()
        onOpenToolsSettings: settingsDrawer.openToTools()
    }

    ActiveInstancesPopover {
        id: instancesPopover
        parent: Overlay.overlay
        store: store
        onOpenConsole: function(mid) { consoleDrawer.openFor(mid) }
        onOpenLoadStudio: function(mid) { loadStudioDrawer.openFor(mid) }
        onOpenModels: window.goTo("models", "library")
    }

    ActivityDrawer {
        id: activityDrawer
        parent: Overlay.overlay
        store: store
        api: api
    }

    InstanceConsoleDrawer {
        id: consoleDrawer
        parent: Overlay.overlay
        store: store
        api: api
        events: events
        onQuantizeRequested: function(mid) { quantWs.prefillModel(mid); window.goTo("quantlab", "") }
    }

    LoadStudioDrawer {
        id: loadStudioDrawer
        parent: Overlay.overlay
        store: store
        api: api
        events: events
        onOpenRuntimes: window.goTo("ops", "runtimes")
    }

    SettingsDrawer {
        id: settingsDrawer
        parent: Overlay.overlay
        store: store
        api: api
        onReplayOnboarding: {
            store.onboardingCompleted = false
            store.onboardingPrompted = false
            onboardingDialog.openWizard()
        }
    }

    FailureDialog {
        id: failureDialog
        parent: Overlay.overlay
        api: api
        onRetry: if (modelId) store.quickLoadModel(modelId)
        onRetrySafe: if (modelId) api.post("/api/v1/models/" + modelId + "/load", { "context_length": 4096, "flash_attention": "auto", "gpu_offload": "all" }, function() { store.refreshInstances() })
        onRetryCpu: if (modelId) api.post("/api/v1/models/" + modelId + "/load", { "context_length": 4096, "gpu_offload": "none" }, function() { store.refreshInstances() })
        onOpenRuntimes: window.goTo("ops", "runtimes")
    }

    OnboardingDialog {
        id: onboardingDialog
        parent: Overlay.overlay
        api: api
        events: events
        recommendation: store.recommendation
        onFinished: store.onboardingCompleted = true
        onGoChat: window.goTo("chat", "")
        onGoRuntimes: window.goTo("ops", "runtimes")
        onGoModels: window.goTo("models", "hub")
    }

    // ---- Toasts (bottom-right above status bar) ----
    ListView {
        id: toastList
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.rightMargin: 16
        anchors.bottomMargin: 42
        width: 440
        height: contentHeight
        spacing: 8
        z: 200
        interactive: false
        model: toastModel
        delegate: Item {
            id: toastDelegate
            required property string text
            required property string kind
            required property int index
            width: toastList.width
            height: 38
            Rectangle {
                anchors.right: parent.right
                width: Math.min(toastList.width, toastLbl.implicitWidth + 28)
                height: 38
                clip: true
                radius: AppTheme.radiusSmall + 2
                color: toastDelegate.kind === "success" ? AppTheme.success
                     : toastDelegate.kind === "error" ? AppTheme.danger : AppTheme.surfaceHi
                border.color: AppTheme.border
                Text {
                    id: toastLbl
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.leftMargin: 14
                    anchors.rightMargin: 14
                    horizontalAlignment: Text.AlignHCenter
                    text: toastDelegate.text
                    elide: Text.ElideRight
                    maximumLineCount: 1
                    color: toastDelegate.kind === "info" ? AppTheme.text : "white"
                    font.pixelSize: AppTheme.fontSmall
                    font.weight: Font.Medium
                }
                MouseArea { anchors.fill: parent; onClicked: toastModel.remove(toastDelegate.index) }
            }
        }
    }
}
