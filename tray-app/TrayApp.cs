using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows.Forms;

namespace YtKaraokeTray
{
    static class Program
    {
        private const string MutexName = "Global\\YtAiKaraokeTrayController_SingleInstance";
        private const string ShowEventName = "Global\\YtAiKaraokeTrayController_ShowWindow";
        private const string ShowAckEventName = "Global\\YtAiKaraokeTrayController_ShowAck";

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        private static void KillZombieSiblings()
        {
            int myPid = Process.GetCurrentProcess().Id;
            string myName = Process.GetCurrentProcess().ProcessName;
            try
            {
                foreach (var p in Process.GetProcessesByName(myName))
                {
                    try
                    {
                        if (p.Id == myPid) continue;
                        p.Kill();
                        p.WaitForExit(2000);
                    }
                    catch { }
                    finally { try { p.Dispose(); } catch { } }
                }
            }
            catch { }
        }

        [STAThread]
        static void Main()
        {
            try { SetProcessDPIAware(); } catch { }
            ServicePointManager.Expect100Continue = false;
            ServicePointManager.DefaultConnectionLimit = 16;

            Mutex mutex = null;
            bool createdNew = false;
            try
            {
                mutex = new Mutex(true, MutexName, out createdNew);
                if (!createdNew)
                {
                    bool acked = false;
                    try
                    {
                        EventWaitHandle ackEv = null;
                        try { ackEv = EventWaitHandle.OpenExisting(ShowAckEventName); ackEv.Reset(); } catch { }
                        try
                        {
                            using (var ev = EventWaitHandle.OpenExisting(ShowEventName)) ev.Set();
                            if (ackEv != null) acked = ackEv.WaitOne(1200);
                        }
                        finally { if (ackEv != null) ackEv.Dispose(); }
                    }
                    catch { }

                    if (acked)
                    {
                        return;
                    }

                    // Existing instance failed to acknowledge (zombie process after quit/crash):
                    // self-heal by terminating the zombie and reclaiming the single-instance mutex!
                    try { mutex.Dispose(); } catch { }
                    mutex = null;
                    KillZombieSiblings();
                    for (int attempt = 0; attempt < 15 && !createdNew; attempt++)
                    {
                        Thread.Sleep(200);
                        try
                        {
                            mutex = new Mutex(true, MutexName, out createdNew);
                            if (!createdNew)
                            {
                                try { mutex.Dispose(); } catch { }
                                mutex = null;
                            }
                        }
                        catch { }
                    }
                    if (!createdNew) return;
                }

                Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
                Application.ThreadException += (s, e) =>
                {
                    try
                    {
                        string logDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), @".gemini\antigravity\scratch\yt-karaoke\backend\tmp");
                        Directory.CreateDirectory(logDir);
                        File.AppendAllText(Path.Combine(logDir, "tray_error.log"), DateTime.Now.ToString("s") + " " + e.Exception + Environment.NewLine, Encoding.UTF8);
                    }
                    catch { }
                };

                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                Application.Run(new MainForm(ShowEventName, ShowAckEventName));
            }
            finally
            {
                if (mutex != null)
                {
                    try { if (createdNew) mutex.ReleaseMutex(); } catch { }
                    try { mutex.Dispose(); } catch { }
                }
            }
        }
    }

    internal static class StudioTheme
    {
        // Obsidian Studio Dark Palette
        public static readonly Color BgCanvas = Color.FromArgb(9, 9, 11);
        public static readonly Color CardBg = Color.FromArgb(18, 18, 22);
        public static readonly Color SurfaceBg = Color.FromArgb(24, 24, 30);
        public static readonly Color SurfaceAlt = Color.FromArgb(20, 20, 26);
        public static readonly Color HeaderBg = Color.FromArgb(26, 26, 34);
        public static readonly Color BorderSubtle = Color.FromArgb(39, 39, 48);
        public static readonly Color BorderHover = Color.FromArgb(63, 63, 76);
        public static readonly Color BtnNeutral = Color.FromArgb(32, 32, 40);
        public static readonly Color BtnHover = Color.FromArgb(44, 44, 54);
        public static readonly Color RowSelected = Color.FromArgb(30, 58, 95);

        public static readonly Color TextPrimary = Color.FromArgb(244, 244, 246);
        public static readonly Color TextSecondary = Color.FromArgb(196, 198, 208);
        public static readonly Color TextMuted = Color.FromArgb(139, 139, 152);

        public static readonly Color AccentWhite = Color.FromArgb(244, 244, 246);
        public static readonly Color AccentGreen = Color.FromArgb(22, 163, 74);
        public static readonly Color AccentGreenBright = Color.FromArgb(74, 222, 128);
        public static readonly Color AccentSky = Color.FromArgb(56, 189, 248);
        public static readonly Color AccentBlue = Color.FromArgb(37, 99, 235);
        public static readonly Color AccentViolet = Color.FromArgb(192, 132, 252);
        public static readonly Color AccentAmber = Color.FromArgb(217, 119, 6);
        public static readonly Color AccentAmberBright = Color.FromArgb(251, 191, 36);
        public static readonly Color AccentRed = Color.FromArgb(220, 38, 38);
        public static readonly Color AccentRedSoft = Color.FromArgb(78, 26, 32);

        [DllImport("dwmapi.dll")]
        private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

        [DllImport("uxtheme.dll", CharSet = CharSet.Unicode)]
        private static extern int SetWindowTheme(IntPtr hwnd, string pszSubAppName, string pszSubIdList);

        public static void ApplyDarkScrollbars(Control ctrl)
        {
            if (ctrl == null) return;
            Action apply = () =>
            {
                try { if (ctrl.IsHandleCreated) SetWindowTheme(ctrl.Handle, "DarkMode_Explorer", null); }
                catch { }
            };
            if (ctrl.IsHandleCreated) apply();
            else ctrl.HandleCreated += (s, e) => apply();
        }

        public static void ApplyDarkTitleBar(IntPtr handle)
        {
            if (handle == IntPtr.Zero) return;
            try
            {
                int useDark = 1;
                if (DwmSetWindowAttribute(handle, 20, ref useDark, sizeof(int)) != 0)
                {
                    DwmSetWindowAttribute(handle, 19, ref useDark, sizeof(int));
                }
                // Win11 caption color = #09090B (BGR: 0x000B0909)
                int captionBgr = 0x000B0909;
                DwmSetWindowAttribute(handle, 35, ref captionBgr, sizeof(int));
            }
            catch { }
        }

        public static void EnableDoubleBuffer(Control ctrl)
        {
            if (ctrl == null) return;
            try
            {
                PropertyInfo pi = typeof(Control).GetProperty("DoubleBuffered", BindingFlags.Instance | BindingFlags.NonPublic);
                if (pi != null) pi.SetValue(ctrl, true, null);
            }
            catch { }
        }

        public static void StyleDarkListView(ListView lv, Font headerFont)
        {
            lv.OwnerDraw = true;
            lv.FullRowSelect = true;
            lv.GridLines = false;
            lv.BorderStyle = BorderStyle.None;
            lv.BackColor = SurfaceBg;
            lv.ForeColor = TextPrimary;
            EnableDoubleBuffer(lv);
            ApplyDarkScrollbars(lv);

            lv.DrawColumnHeader += (s, e) =>
            {
                using (var bg = new SolidBrush(HeaderBg))
                using (var border = new Pen(BorderSubtle, 1))
                {
                    e.Graphics.FillRectangle(bg, e.Bounds);
                    e.Graphics.DrawLine(border, e.Bounds.Left, e.Bounds.Bottom - 1, e.Bounds.Right, e.Bounds.Bottom - 1);
                    e.Graphics.DrawLine(border, e.Bounds.Right - 1, e.Bounds.Top + 4, e.Bounds.Right - 1, e.Bounds.Bottom - 5);
                }
                Rectangle textRect = new Rectangle(e.Bounds.X + 8, e.Bounds.Y, Math.Max(0, e.Bounds.Width - 12), e.Bounds.Height);
                TextRenderer.DrawText(
                    e.Graphics,
                    e.Header.Text,
                    headerFont,
                    textRect,
                    TextMuted,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis
                );
            };

            lv.DrawItem += (s, e) =>
            {
                // Drawn per sub-item so every column shares consistent dark styling
            };

            lv.DrawSubItem += (s, e) =>
            {
                bool selected = e.Item.Selected;
                Color bgCol = selected ? RowSelected : ((e.ItemIndex % 2 == 0) ? SurfaceBg : SurfaceAlt);
                using (var bg = new SolidBrush(bgCol))
                using (var line = new Pen(Color.FromArgb(28, 28, 36), 1))
                {
                    e.Graphics.FillRectangle(bg, e.Bounds);
                    e.Graphics.DrawLine(line, e.Bounds.Left, e.Bounds.Bottom - 1, e.Bounds.Right, e.Bounds.Bottom - 1);
                }
                Color fgCol = e.ColumnIndex == 0 ? e.Item.ForeColor : e.SubItem.ForeColor;
                if (fgCol.IsEmpty || fgCol == Color.Black) fgCol = TextPrimary;
                if (selected && fgCol == TextMuted) fgCol = TextPrimary;
                Font useFont = (e.ColumnIndex == 0 && e.Item.Font != null) ? e.Item.Font : lv.Font;
                Rectangle textRect = new Rectangle(e.Bounds.X + 8, e.Bounds.Y, Math.Max(0, e.Bounds.Width - 12), e.Bounds.Height);
                TextRenderer.DrawText(
                    e.Graphics,
                    e.SubItem.Text,
                    useFont,
                    textRect,
                    fgCol,
                    TextFormatFlags.Left | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix
                );
            };
        }
    }

    internal sealed class StudioButton : Button
    {
        public StudioButton()
        {
            SetStyle(ControlStyles.UserPaint | ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer, true);
            FlatStyle = FlatStyle.Flat;
            Cursor = Cursors.Hand;
            TabStop = false;
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            Color bg = Enabled ? BackColor : Color.FromArgb(24, 24, 30);
            Color fg = Enabled ? ForeColor : Color.FromArgb(98, 100, 114);
            Color bd = Enabled ? FlatAppearance.BorderColor : Color.FromArgb(34, 34, 42);
            using (var br = new SolidBrush(bg))
            using (var pen = new Pen(bd, 1))
            {
                e.Graphics.FillRectangle(br, ClientRectangle);
                e.Graphics.DrawRectangle(pen, 0, 0, Width - 1, Height - 1);
            }
            TextRenderer.DrawText(
                e.Graphics,
                Text,
                Font,
                ClientRectangle,
                fg,
                TextFormatFlags.HorizontalCenter | TextFormatFlags.VerticalCenter | TextFormatFlags.EndEllipsis | TextFormatFlags.NoPrefix
            );
        }
    }

    sealed class ProcessJobTracker : IDisposable
    {
        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
        private static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

        [DllImport("kernel32.dll")]
        private static extern bool SetInformationJobObject(IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

        [DllImport("kernel32.dll")]
        private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

        [DllImport("kernel32.dll")]
        private static extern bool CloseHandle(IntPtr hObject);

        [StructLayout(LayoutKind.Sequential)]
        struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        private const int JobObjectExtendedLimitInformation = 9;
        private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000;
        private IntPtr _handle;

        public ProcessJobTracker()
        {
            _handle = CreateJobObject(IntPtr.Zero, null);
            if (_handle == IntPtr.Zero) return;
            var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            int len = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
            IntPtr ptr = Marshal.AllocHGlobal(len);
            try
            {
                Marshal.StructureToPtr(info, ptr, false);
                SetInformationJobObject(_handle, JobObjectExtendedLimitInformation, ptr, (uint)len);
            }
            finally { Marshal.FreeHGlobal(ptr); }
        }

        public void AddProcess(Process p)
        {
            if (_handle != IntPtr.Zero && p != null && !p.HasExited)
            {
                try { AssignProcessToJobObject(_handle, p.Handle); } catch { }
            }
        }

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                CloseHandle(_handle);
                _handle = IntPtr.Zero;
            }
        }
    }

    public class MainForm : Form
    {
        private static readonly string ProjectRoot = ResolveProjectRoot();
        private static readonly string BackendDir = Path.Combine(ProjectRoot, "backend");
        private static readonly string ExtensionDir = Path.Combine(ProjectRoot, "extension");
        private static readonly string PythonExe = Path.Combine(BackendDir, @".venv\Scripts\python.exe");
        private static readonly string MainPy = Path.Combine(BackendDir, "main.py");
        private static readonly string TokenPath = Path.Combine(BackendDir, ".admin_token");
        private static readonly string FirefoxProfileDir = Path.Combine(BackendDir, ".yt_firefox_profile");
        private const string ApiBase = "http://127.0.0.1:18765";

        private static string ResolveProjectRoot()
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory;
            string parent = Directory.GetParent(exeDir.TrimEnd('\\')) != null ? Directory.GetParent(exeDir.TrimEnd('\\')).FullName : "";
            if (!string.IsNullOrEmpty(parent) && Directory.Exists(Path.Combine(parent, "backend"))) return parent;
            if (Directory.Exists(Path.Combine(exeDir, "backend"))) return exeDir;
            return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), @".gemini\antigravity\scratch\yt-karaoke");
        }

        [DllImport("user32.dll", SetLastError = true)]
        private static extern bool DestroyIcon(IntPtr hIcon);

        private sealed class SongEntry
        {
            public string VideoId;
            public string Mode;
            public string Title;
            public string Storage;
            public double SizeMb;
            public string Url;
        }

        private readonly ProcessJobTracker _jobTracker = new ProcessJobTracker();
        private readonly EventWaitHandle _showWindowEvent;
        private readonly EventWaitHandle _showAckEvent;
        private readonly CancellationTokenSource _cts = new CancellationTokenSource();
        private readonly JavaScriptSerializer _json = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };

        private Process _backendProcess;
        private readonly object _procLock = new object();
        private readonly List<string> _recentStartupStderr = new List<string>();
        private long _lifecycleGen = 0;
        private bool _transitionInFlight = false;
        private bool _isExiting = false;
        private bool _pollInFlight = false;
        private bool _trayHintShown = false;
        private bool _backendOnline = false;
        private bool _starting = false;
        private string _deviceMode = "auto";
        private string _storageMode = "local";
        private bool _gdriveConnected = false;
        private bool _pauseNewJobs = false;
        private bool _limitsInitialized = false;
        private bool _updateInFlight = false;
        private string _lastCacheSig = "";
        private string _lastCatalogVersion = "";
        private string _lastActivitySig = "";
        private List<SongEntry> _allCachedSongs = new List<SongEntry>();

        // Tray
        private NotifyIcon _trayIcon;
        private ContextMenuStrip _trayMenu;
        private ToolStripMenuItem _trayStatsItem;
        private ToolStripMenuItem _trayToggleItem;
        private ToolStripMenuItem _trayPauseItem;
        private ToolStripMenuItem _trayModeAuto;
        private ToolStripMenuItem _trayModeGpu;
        private ToolStripMenuItem _trayModeCpu;
        private Icon _iconRunning;
        private Icon _iconStopped;

        // Fonts
        private float _dpiScale = 1.0f;
        private Font _fontTitle;
        private Font _fontSubtitle;
        private Font _fontSection;
        private Font _fontKpiNum;
        private Font _fontKpiSub;
        private Font _fontBtn;
        private Font _fontBtnBold;
        private Font _fontModeActive;
        private Font _fontModeNormal;
        private Font _fontList;
        private Font _fontListBold;
        private Font _fontListHeader;
        private Font _fontMono;

        // Header Controls
        private Label _lblTitle;
        private Label _lblStatusPill;
        private Label _lblNodeSubtitle;
        private Button _btnToggleServer;
        private Button _btnManageInvites;
        private Button _btnYoutubeAuth;
        private Button _btnAutoUpdateExt;
        private Button _btnCheckUpdate;

        // 4 KPI Cards
        private Panel _cardUsers;
        private Label _lblUsersNum;
        private Label _lblUsersSub;

        private Panel _cardJobs;
        private Label _lblJobsNum;
        private Label _lblJobsSub;

        private Panel _cardCacheKpi;
        private Label _lblCacheNum;
        private Label _lblCacheSub;

        private Panel _cardVramKpi;
        private Label _lblVramNum;
        private Label _lblVramSub;

        // Left Column Cards
        private Panel _cardActivity;
        private Label _lblActivityTitle;
        private Label _lblActivityBadge;
        private Panel _lvActivityHost;
        private ListView _lvActivity;

        private Panel _cardSongs;
        private Label _lblSongsTitle;
        private TextBox _txtSongFilter;
        private Label _lblSongsCount;
        private Panel _lvSongsHost;
        private ListView _lvSongs;
        private Button _btnOpenSong;
        private Button _btnCopyLink;
        private Button _btnDelSong;
        private Button _btnClearAll;

        // Right Column Cards
        private Panel _cardOverload;
        private Label _lblOverloadTitle;
        private Button _btnAuto;
        private Button _btnGpu;
        private Button _btnCpu;
        private Button _btnPauseNew;
        private Label _lblQCap;
        private NumericUpDown _numMaxQueue;
        private Label _lblRateCap;
        private NumericUpDown _numRateLimit;
        private Label _lblClientCap;
        private NumericUpDown _numMaxClients;
        private Label _lblDurCap;
        private NumericUpDown _numMaxDurationMin;
        private Button _btnApplyLimits;

        private Panel _cardGdrive;
        private Label _lblGdriveTitle;
        private Label _lblGdriveStatus;
        private Button _btnConnectGdrive;
        private Button _btnMigrateGdrive;
        private Button _btnToggleStorage;

        private Panel _cardLogs;
        private Label _lblLogsTitle;
        private Button _btnClearLogs;
        private TextBox _txtLogs;

        // Footer
        private Label _lblFooterHint;
        private Button _btnHideTray;
        private Button _btnQuit;

        private System.Windows.Forms.Timer _pollTimer;

        private int S(int px)
        {
            return (int)Math.Round(px * _dpiScale);
        }

        public MainForm(string showEventName, string showAckEventName)
        {
            using (var g = Graphics.FromHwnd(IntPtr.Zero))
            {
                _dpiScale = Math.Max(1.0f, g.DpiX / 96.0f);
            }

            _fontTitle = new Font("Microsoft JhengHei UI", 16f, FontStyle.Bold);
            _fontSubtitle = new Font("Microsoft JhengHei UI", 9.2f, FontStyle.Regular);
            _fontSection = new Font("Microsoft JhengHei UI", 9.8f, FontStyle.Bold);
            _fontKpiNum = new Font("Microsoft JhengHei UI", 18.5f, FontStyle.Bold);
            _fontKpiSub = new Font("Microsoft JhengHei UI", 9.2f, FontStyle.Regular);
            _fontBtn = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Regular);
            _fontBtnBold = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Bold);
            _fontModeActive = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Bold);
            _fontModeNormal = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Regular);
            _fontList = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Regular);
            _fontListBold = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Bold);
            _fontListHeader = new Font("Microsoft JhengHei UI", 8.8f, FontStyle.Bold);
            _fontMono = new Font("Consolas", 9.2f, FontStyle.Regular);

            _showWindowEvent = new EventWaitHandle(false, EventResetMode.AutoReset, showEventName);
            _showAckEvent = new EventWaitHandle(false, EventResetMode.ManualReset, showAckEventName);
            _iconRunning = CreateTrayIcon(true);
            _iconStopped = CreateTrayIcon(false);

            BuildUI();
            BuildTray();
            StartShowEventListener();

            _pollTimer = new System.Windows.Forms.Timer { Interval = 2500 };
            _pollTimer.Tick += async (s, e) => await PollAllAsync();
            _pollTimer.Start();

            this.Shown += async (s, e) =>
            {
                LayoutWorkspace();
                await PollAllAsync();
                if (!_backendOnline)
                {
                    await AutoSyncOnStartupAsync();
                    await StartBackendAsync();
                }
            };
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            StudioTheme.ApplyDarkTitleBar(this.Handle);
        }

        private Icon CreateTrayIcon(bool running)
        {
            using (var bmp = new Bitmap(32, 32))
            using (var g = Graphics.FromImage(bmp))
            {
                g.SmoothingMode = SmoothingMode.AntiAlias;
                g.Clear(Color.Transparent);
                using (var bg = new SolidBrush(running ? Color.FromArgb(24, 24, 30) : Color.FromArgb(52, 52, 60)))
                using (var ring = new Pen(running ? Color.FromArgb(230, 230, 240) : Color.FromArgb(130, 130, 140), 1.5f))
                {
                    g.FillEllipse(bg, 1, 1, 30, 30);
                    g.DrawEllipse(ring, 2, 2, 28, 28);
                }
                using (var white = new SolidBrush(Color.White))
                using (var pen = new Pen(Color.White, 2.0f))
                {
                    g.FillRectangle(white, 13, 7, 6, 9);
                    g.FillEllipse(white, 13, 5, 6, 5);
                    g.FillEllipse(white, 13, 13, 6, 5);
                    g.DrawArc(pen, 10, 10, 12, 11, 0, 180);
                    g.DrawLine(pen, 16, 21, 16, 25);
                    g.DrawLine(pen, 12, 25, 20, 25);
                }
                Color dotColor = running ? Color.FromArgb(74, 222, 128) : Color.FromArgb(239, 68, 68);
                using (var border = new SolidBrush(Color.FromArgb(12, 12, 16)))
                using (var dot = new SolidBrush(dotColor))
                {
                    g.FillEllipse(border, 21, 21, 11, 11);
                    g.FillEllipse(dot, 23, 23, 7, 7);
                }
                IntPtr hIcon = bmp.GetHicon();
                try
                {
                    using (var temp = Icon.FromHandle(hIcon))
                    {
                        return (Icon)temp.Clone();
                    }
                }
                finally
                {
                    DestroyIcon(hIcon);
                }
            }
        }

        private Panel MakeCard(Color? accentTopColor = null)
        {
            var p = new Panel { BackColor = StudioTheme.CardBg };
            StudioTheme.EnableDoubleBuffer(p);
            Color? accent = accentTopColor;
            p.Paint += (s, e) =>
            {
                using (var pen = new Pen(StudioTheme.BorderSubtle, 1))
                {
                    e.Graphics.DrawRectangle(pen, 0, 0, p.Width - 1, p.Height - 1);
                }
                if (accent.HasValue)
                {
                    using (var br = new SolidBrush(accent.Value))
                    {
                        e.Graphics.FillRectangle(br, 1, 1, p.Width - 2, S(3));
                    }
                }
            };
            return p;
        }

        private Panel MakeListHost()
        {
            var p = new Panel { BackColor = StudioTheme.SurfaceBg, Padding = new Padding(1) };
            p.Paint += (s, e) =>
            {
                using (var pen = new Pen(StudioTheme.BorderSubtle, 1))
                    e.Graphics.DrawRectangle(pen, 0, 0, p.Width - 1, p.Height - 1);
            };
            return p;
        }

        private Button MakeButton(string text, Color bg, Color fg, bool bold = false)
        {
            var btn = new StudioButton
            {
                Text = text,
                BackColor = bg,
                ForeColor = fg,
                Font = bold ? _fontBtnBold : _fontBtn
            };
            btn.FlatAppearance.BorderSize = 1;
            btn.FlatAppearance.BorderColor = StudioTheme.BorderSubtle;
            return btn;
        }

        private NumericUpDown MakeNum(int min, int max, int val)
        {
            return new NumericUpDown
            {
                Minimum = min,
                Maximum = max,
                Value = val,
                Font = _fontBtn,
                BackColor = StudioTheme.SurfaceBg,
                ForeColor = StudioTheme.TextPrimary,
                BorderStyle = BorderStyle.FixedSingle
            };
        }

        private void BuildUI()
        {
            AutoScaleMode = AutoScaleMode.None;
            Text = "YouTube AI 唱K 控制台";
            Icon = _iconRunning;
            ClientSize = new Size(S(1180), S(790));
            MinimumSize = new Size(S(980), S(680));
            FormBorderStyle = FormBorderStyle.Sizable;
            MaximizeBox = true;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = StudioTheme.BgCanvas;
            ForeColor = StudioTheme.TextPrimary;
            Font = _fontBtn;
            DoubleBuffered = true;

            // ---------------- Header ----------------
            _lblTitle = new Label
            {
                Text = "YouTube AI 唱K",
                Font = _fontTitle,
                ForeColor = StudioTheme.TextPrimary,
                AutoSize = true
            };
            Controls.Add(_lblTitle);

            _lblStatusPill = new Label
            {
                Text = "檢查中",
                Font = new Font("Microsoft JhengHei UI", 9.0f, FontStyle.Bold),
                ForeColor = Color.White,
                BackColor = StudioTheme.BtnNeutral,
                TextAlign = ContentAlignment.MiddleCenter
            };
            Controls.Add(_lblStatusPill);

            _lblNodeSubtitle = new Label
            {
                Text = "正在連線本機 AI 引擎與 NAS 遙測...",
                Font = _fontSubtitle,
                ForeColor = StudioTheme.TextMuted,
                AutoSize = true
            };
            Controls.Add(_lblNodeSubtitle);

            _btnToggleServer = MakeButton("啟動唱K 服務", StudioTheme.AccentWhite, Color.FromArgb(12, 12, 16), true);
            _btnToggleServer.Click += async (s, e) =>
            {
                if (_backendOnline || _starting) await StopBackendAsync();
                else await StartBackendAsync();
            };
            Controls.Add(_btnToggleServer);

            _btnManageInvites = MakeButton("邀請碼管理", Color.FromArgb(29, 78, 216), Color.White, true);
            _btnManageInvites.Click += (s, e) => OpenInviteManagerDialog();
            Controls.Add(_btnManageInvites);

            _btnYoutubeAuth = MakeButton("YouTube 驗證", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, true);
            _btnYoutubeAuth.Click += async (s, e) => await OpenYouTubeFirefoxAuthAsync();
            Controls.Add(_btnYoutubeAuth);
            RefreshYouTubeAuthButton();

            _btnAutoUpdateExt = MakeButton("更新插件", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnAutoUpdateExt.Click += async (s, e) => await TriggerAutoReloadExtensionAsync();
            Controls.Add(_btnAutoUpdateExt);

            _btnCheckUpdate = MakeButton("檢查更新", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnCheckUpdate.Click += async (s, e) => await CheckAndApplyGitHubUpdateAsync();
            Controls.Add(_btnCheckUpdate);

            // ---------------- 4 KPI Cards ----------------
            _cardUsers = MakeCard(StudioTheme.AccentGreen);
            _cardUsers.Controls.Add(new Label { Text = "實時在線", Font = _fontSection, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(14)), AutoSize = true });
            _lblUsersNum = new Label { Text = "0 人", Font = _fontKpiNum, ForeColor = StudioTheme.TextPrimary, Location = new Point(S(16), S(36)), AutoSize = true };
            _lblUsersSub = new Label { Text = "0 唱K · 0 連線", Font = _fontKpiSub, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(70)), AutoSize = true };
            _cardUsers.Controls.AddRange(new Control[] { _lblUsersNum, _lblUsersSub });
            Controls.Add(_cardUsers);

            _cardJobs = MakeCard(StudioTheme.AccentSky);
            _cardJobs.Controls.Add(new Label { Text = "任務與 K 房", Font = _fontSection, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(14)), AutoSize = true });
            _lblJobsNum = new Label { Text = "待機中", Font = _fontKpiNum, ForeColor = StudioTheme.TextPrimary, Location = new Point(S(16), S(36)), AutoSize = true };
            _lblJobsSub = new Label { Text = "排隊 0 · 0 間 K 房", Font = _fontKpiSub, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(70)), AutoSize = true };
            _cardJobs.Controls.AddRange(new Control[] { _lblJobsNum, _lblJobsSub });
            Controls.Add(_cardJobs);

            _cardCacheKpi = MakeCard(StudioTheme.AccentViolet);
            _cardCacheKpi.Controls.Add(new Label { Text = "已快取歌庫", Font = _fontSection, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(14)), AutoSize = true });
            _lblCacheNum = new Label { Text = "0 首", Font = _fontKpiNum, ForeColor = StudioTheme.TextPrimary, Location = new Point(S(16), S(36)), AutoSize = true };
            _lblCacheSub = new Label { Text = "本地 0 MB", Font = _fontKpiSub, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(70)), AutoSize = true };
            _cardCacheKpi.Controls.AddRange(new Control[] { _lblCacheNum, _lblCacheSub });
            Controls.Add(_cardCacheKpi);

            _cardVramKpi = MakeCard(StudioTheme.AccentAmber);
            _cardVramKpi.Controls.Add(new Label { Text = "GPU 顯存", Font = _fontSection, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(14)), AutoSize = true });
            _lblVramNum = new Label { Text = "—", Font = _fontKpiNum, ForeColor = StudioTheme.TextPrimary, Location = new Point(S(16), S(36)), AutoSize = true };
            _lblVramSub = new Label { Text = "主服務佔 0 MB", Font = _fontKpiSub, ForeColor = StudioTheme.TextMuted, Location = new Point(S(16), S(70)), AutoSize = true };
            _cardVramKpi.Controls.AddRange(new Control[] { _lblVramNum, _lblVramSub });
            Controls.Add(_cardVramKpi);

            // ---------------- Left Top: Live Activity Feed ----------------
            _cardActivity = MakeCard();
            _lblActivityTitle = new Label
            {
                Text = "實時動態（唱緊咩歌・處理中任務・K 房）",
                Font = _fontSection,
                ForeColor = StudioTheme.TextPrimary,
                AutoSize = true
            };
            _lblActivityBadge = new Label
            {
                Text = "目前待機",
                Font = new Font("Microsoft JhengHei UI", 8.8f, FontStyle.Bold),
                ForeColor = StudioTheme.TextMuted,
                BackColor = StudioTheme.SurfaceBg,
                TextAlign = ContentAlignment.MiddleCenter
            };
            _lvActivityHost = MakeListHost();
            _lvActivity = new ListView
            {
                Dock = DockStyle.Fill,
                View = View.Details,
                MultiSelect = false,
                Font = _fontList,
                SmallImageList = new ImageList { ImageSize = new Size(1, S(28)) }
            };
            StudioTheme.StyleDarkListView(_lvActivity, _fontListHeader);
            _lvActivity.Columns.Add("狀態", S(104));
            _lvActivity.Columns.Add("歌曲 / 房間動態", S(320));
            _lvActivity.Columns.Add("來源", S(66));
            _lvActivity.Columns.Add("用戶 / 進度", S(140));
            _lvActivity.DoubleClick += (s, e) => OpenSelectedActivityLink();
            _lvActivityHost.Controls.Add(_lvActivity);
            _cardActivity.Controls.AddRange(new Control[] { _lblActivityTitle, _lblActivityBadge, _lvActivityHost });
            Controls.Add(_cardActivity);

            // ---------------- Left Bottom: Cached Songs Library ----------------
            _cardSongs = MakeCard();
            _lblSongsTitle = new Label
            {
                Text = "已快取歌庫（雙擊開 YouTube）",
                Font = _fontSection,
                ForeColor = StudioTheme.TextPrimary,
                AutoSize = true
            };
            _txtSongFilter = new TextBox
            {
                BackColor = StudioTheme.SurfaceBg,
                ForeColor = StudioTheme.TextPrimary,
                BorderStyle = BorderStyle.FixedSingle,
                Font = _fontBtn
            };
            _txtSongFilter.TextChanged += (s, e) => RenderFilteredSongs();
            _lblSongsCount = new Label
            {
                Text = "搜尋歌名...",
                Font = _fontSubtitle,
                ForeColor = StudioTheme.TextMuted,
                TextAlign = ContentAlignment.MiddleRight
            };
            _lvSongsHost = MakeListHost();
            _lvSongs = new ListView
            {
                Dock = DockStyle.Fill,
                View = View.Details,
                MultiSelect = false,
                Font = _fontList,
                SmallImageList = new ImageList { ImageSize = new Size(1, S(26)) }
            };
            StudioTheme.StyleDarkListView(_lvSongs, _fontListHeader);
            _lvSongs.Columns.Add("歌名", S(360));
            _lvSongs.Columns.Add("位置", S(74));
            _lvSongs.Columns.Add("容量", S(80));
            _lvSongs.Columns.Add("YouTube ID", S(116));
            _lvSongs.DoubleClick += (s, e) => OpenSelectedSongLink();
            _lvSongsHost.Controls.Add(_lvSongs);

            _btnOpenSong = MakeButton("開啟 YouTube", StudioTheme.AccentWhite, Color.FromArgb(12, 12, 16), true);
            _btnOpenSong.Click += (s, e) => OpenSelectedSongLink();
            _btnCopyLink = MakeButton("複製連結", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnCopyLink.Click += (s, e) => CopySelectedSongLink();
            _btnDelSong = MakeButton("刪除此歌", StudioTheme.AccentRedSoft, StudioTheme.TextPrimary, false);
            _btnDelSong.Click += async (s, e) => await DeleteSelectedSongAsync();
            _btnClearAll = MakeButton("清空全部", StudioTheme.AccentRedSoft, StudioTheme.TextPrimary, false);
            _btnClearAll.Click += async (s, e) => await ClearAllCacheAsync();

            _cardSongs.Controls.AddRange(new Control[]
            {
                _lblSongsTitle, _txtSongFilter, _lblSongsCount, _lvSongsHost,
                _btnOpenSong, _btnCopyLink, _btnDelSong, _btnClearAll
            });
            Controls.Add(_cardSongs);

            // ---------------- Right Top: Performance & Overload Limits ----------------
            _cardOverload = MakeCard();
            _lblOverloadTitle = new Label
            {
                Text = "效能模式與防爆限流",
                Font = _fontSection,
                ForeColor = StudioTheme.TextPrimary,
                AutoSize = true
            };
            _btnAuto = MakeButton("動態防爆", StudioTheme.AccentWhite, Color.FromArgb(12, 12, 16), true);
            _btnGpu = MakeButton("強制 GPU", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnCpu = MakeButton("純 CPU", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnAuto.Click += async (s, e) => await SetDeviceModeAsync("auto");
            _btnGpu.Click += async (s, e) => await SetDeviceModeAsync("gpu");
            _btnCpu.Click += async (s, e) => await SetDeviceModeAsync("cpu");

            _btnPauseNew = MakeButton("接受新歌拆軌中", StudioTheme.AccentGreen, Color.White, true);
            _btnPauseNew.Click += async (s, e) => await TogglePauseNewJobsAsync();

            _lblQCap = new Label { Text = "排隊上限", Font = _fontSubtitle, ForeColor = StudioTheme.TextMuted, AutoSize = true };
            _numMaxQueue = MakeNum(1, 20, 3);
            _lblRateCap = new Label { Text = "每10分新歌", Font = _fontSubtitle, ForeColor = StudioTheme.TextMuted, AutoSize = true };
            _numRateLimit = MakeNum(1, 50, 5);
            _lblClientCap = new Label { Text = "連線上限", Font = _fontSubtitle, ForeColor = StudioTheme.TextMuted, AutoSize = true };
            _numMaxClients = MakeNum(5, 500, 100);
            _lblDurCap = new Label { Text = "片長上限(分)", Font = _fontSubtitle, ForeColor = StudioTheme.TextMuted, AutoSize = true };
            _numMaxDurationMin = MakeNum(1, 180, 15);

            _btnApplyLimits = MakeButton("套用限流設定", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, true);
            _btnApplyLimits.Click += async (s, e) => await ApplyOverloadLimitsAsync();

            _cardOverload.Controls.AddRange(new Control[]
            {
                _lblOverloadTitle, _btnAuto, _btnGpu, _btnCpu, _btnPauseNew,
                _lblQCap, _numMaxQueue, _lblRateCap, _numRateLimit,
                _lblClientCap, _numMaxClients, _lblDurCap, _numMaxDurationMin,
                _btnApplyLimits
            });
            Controls.Add(_cardOverload);

            // ---------------- Right Middle: Google Drive Cloud Cache ----------------
            _cardGdrive = MakeCard();
            _lblGdriveTitle = new Label
            {
                Text = "Google Drive 雲端快取",
                Font = _fontSection,
                ForeColor = StudioTheme.TextPrimary,
                AutoSize = true
            };
            _lblGdriveStatus = new Label
            {
                Text = "檢查中...",
                Font = _fontSubtitle,
                ForeColor = StudioTheme.TextMuted,
                AutoSize = false
            };
            _btnConnectGdrive = MakeButton("連接 Drive", StudioTheme.AccentWhite, Color.FromArgb(12, 12, 16), true);
            _btnConnectGdrive.Click += async (s, e) => await ConnectGoogleDriveAsync();
            _btnMigrateGdrive = MakeButton("遷移上雲端", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnMigrateGdrive.Click += async (s, e) => await MigrateToGdriveAsync();
            _btnToggleStorage = MakeButton("本地模式", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnToggleStorage.Click += async (s, e) => await ToggleStorageModeAsync();

            _cardGdrive.Controls.AddRange(new Control[]
            {
                _lblGdriveTitle, _lblGdriveStatus,
                _btnConnectGdrive, _btnMigrateGdrive, _btnToggleStorage
            });
            Controls.Add(_cardGdrive);

            // ---------------- Right Bottom: Live Console Logs ----------------
            _cardLogs = MakeCard();
            _lblLogsTitle = new Label
            {
                Text = "系統實時日誌",
                Font = _fontSection,
                ForeColor = StudioTheme.TextPrimary,
                AutoSize = true
            };
            _btnClearLogs = MakeButton("清除", StudioTheme.BtnNeutral, StudioTheme.TextMuted, false);
            _btnClearLogs.Font = new Font("Microsoft JhengHei UI", 8.6f);
            _btnClearLogs.Click += (s, e) => _txtLogs.Clear();

            _txtLogs = new TextBox
            {
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                BackColor = Color.FromArgb(11, 11, 15),
                ForeColor = Color.FromArgb(190, 196, 208),
                Font = _fontMono,
                BorderStyle = BorderStyle.FixedSingle
            };
            StudioTheme.ApplyDarkScrollbars(_txtLogs);
            _cardLogs.Controls.AddRange(new Control[] { _lblLogsTitle, _btnClearLogs, _txtLogs });
            Controls.Add(_cardLogs);

            // ---------------- Footer ----------------
            _lblFooterHint = new Label
            {
                Text = "本機節點 127.0.0.1:18765 · 關閉視窗會縮小至系統列，不會中斷唱K",
                Font = _fontSubtitle,
                ForeColor = StudioTheme.TextMuted,
                AutoSize = true
            };
            Controls.Add(_lblFooterHint);

            _btnHideTray = MakeButton("縮小至系統列", StudioTheme.BtnNeutral, StudioTheme.TextPrimary, false);
            _btnHideTray.Click += (s, e) => MinimizeToTray();
            Controls.Add(_btnHideTray);

            _btnQuit = MakeButton("完全結束", StudioTheme.AccentRedSoft, StudioTheme.TextPrimary, true);
            _btnQuit.Click += (s, e) => QuitApplication();
            Controls.Add(_btnQuit);

            this.Resize += (s, e) =>
            {
                if (WindowState != FormWindowState.Minimized) LayoutWorkspace();
            };
            LayoutWorkspace();
        }

        private void LayoutWorkspace()
        {
            int cw = ClientSize.Width;
            int ch = ClientSize.Height;
            if (cw < 400 || ch < 300) return;

            SuspendLayout();
            try
            {
                int pad = S(20);
                int gap = S(14);
                int innerW = cw - pad * 2;

                // 1) Header Row
                int hy = S(14);
                _lblTitle.Location = new Point(pad, hy);
                _lblStatusPill.SetBounds(pad + _lblTitle.PreferredWidth + S(12), hy + S(5), S(86), S(26));
                _lblNodeSubtitle.Location = new Point(pad, hy + S(36));

                int btnH = S(36);
                int btnY = hy + S(8);
                int bGap = S(8);
                int wUpd = S(92);
                int wExt = S(92);
                int wYt = S(132);
                int wInv = S(106);
                int wSrv = S(128);
                int rx = pad + innerW;
                _btnCheckUpdate.SetBounds(rx - wUpd, btnY, wUpd, btnH); rx -= (wUpd + bGap);
                _btnAutoUpdateExt.SetBounds(rx - wExt, btnY, wExt, btnH); rx -= (wExt + bGap);
                _btnYoutubeAuth.SetBounds(rx - wYt, btnY, wYt, btnH); rx -= (wYt + bGap);
                _btnManageInvites.SetBounds(rx - wInv, btnY, wInv, btnH); rx -= (wInv + bGap);
                _btnToggleServer.SetBounds(rx - wSrv, btnY, wSrv, btnH);

                // 2) 4 KPI Cards
                int kpiY = S(78);
                int kpiH = S(98);
                int kpiW = (innerW - gap * 3) / 4;
                int kpiWLast = innerW - (kpiW + gap) * 3;
                _cardUsers.SetBounds(pad, kpiY, kpiW, kpiH);
                _cardJobs.SetBounds(pad + (kpiW + gap), kpiY, kpiW, kpiH);
                _cardCacheKpi.SetBounds(pad + (kpiW + gap) * 2, kpiY, kpiW, kpiH);
                _cardVramKpi.SetBounds(pad + (kpiW + gap) * 3, kpiY, kpiWLast, kpiH);

                // 3) Footer
                int footH = S(36);
                int footY = ch - pad - footH;
                _btnQuit.SetBounds(pad + innerW - S(108), footY, S(108), footH);
                _btnHideTray.SetBounds(_btnQuit.Left - S(10) - S(140), footY, S(140), footH);
                _lblFooterHint.Location = new Point(pad, footY + S(9));

                // 4) Main 2-Column Workspace
                int workY = kpiY + kpiH + gap;
                int workH = Math.Max(S(320), footY - gap - workY);
                int leftW = (int)Math.Round((innerW - gap) * 0.60);
                int rightW = innerW - gap - leftW;
                int rightX = pad + leftW + gap;

                // ---- Left Column: Live Activity (44%) + Cached Songs (56%) ----
                int actH = Math.Max(S(200), (int)Math.Round((workH - gap) * 0.44));
                int songsH = workH - gap - actH;
                _cardActivity.SetBounds(pad, workY, leftW, actH);
                _cardSongs.SetBounds(pad, workY + actH + gap, leftW, songsH);

                // Inside _cardActivity
                int cPad = S(14);
                _lblActivityTitle.Location = new Point(cPad, S(12));
                _lblActivityBadge.SetBounds(leftW - cPad - S(116), S(10), S(116), S(24));
                _lvActivityHost.SetBounds(cPad, S(42), leftW - cPad * 2, Math.Max(S(80), actH - S(56)));
                int actListW = Math.Max(S(240), _lvActivity.ClientSize.Width);
                int colStatus = S(104);
                int colSrc = S(68);
                int colInfo = S(142);
                int colSong = Math.Max(S(140), actListW - colStatus - colSrc - colInfo);
                _lvActivity.Columns[0].Width = colStatus;
                _lvActivity.Columns[1].Width = colSong;
                _lvActivity.Columns[2].Width = colSrc;
                _lvActivity.Columns[3].Width = colInfo;

                // Inside _cardSongs
                _lblSongsTitle.Location = new Point(cPad, S(13));
                int filterW = S(186);
                _txtSongFilter.SetBounds(leftW - cPad - filterW, S(10), filterW, S(26));
                _lblSongsCount.SetBounds(_txtSongFilter.Left - S(130), S(12), S(122), S(22));

                int songBtnH = S(34);
                int songBtnY = songsH - cPad - songBtnH;
                _lvSongsHost.SetBounds(cPad, S(44), leftW - cPad * 2, Math.Max(S(80), songBtnY - S(10) - S(44)));
                int songListW = Math.Max(S(240), _lvSongs.ClientSize.Width);
                int scLoc = S(74);
                int scSize = S(78);
                int scId = S(116);
                int scTitle = Math.Max(S(150), songListW - scLoc - scSize - scId);
                _lvSongs.Columns[0].Width = scTitle;
                _lvSongs.Columns[1].Width = scLoc;
                _lvSongs.Columns[2].Width = scSize;
                _lvSongs.Columns[3].Width = scId;

                int sbGap = S(8);
                int sbX = cPad;
                _btnOpenSong.SetBounds(sbX, songBtnY, S(128), songBtnH); sbX += S(128) + sbGap;
                _btnCopyLink.SetBounds(sbX, songBtnY, S(94), songBtnH); sbX += S(94) + sbGap;
                _btnDelSong.SetBounds(sbX, songBtnY, S(94), songBtnH); sbX += S(94) + sbGap;
                _btnClearAll.SetBounds(sbX, songBtnY, S(94), songBtnH);

                // ---- Right Column: Overload (208px) + GDrive (116px) + Live Logs (Remaining) ----
                int ovH = S(208);
                int gdH = S(116);
                int logH = Math.Max(S(110), workH - ovH - gdH - gap * 2);
                _cardOverload.SetBounds(rightX, workY, rightW, ovH);
                _cardGdrive.SetBounds(rightX, workY + ovH + gap, rightW, gdH);
                _cardLogs.SetBounds(rightX, workY + ovH + gdH + gap * 2, rightW, logH);

                // Inside _cardOverload
                int rInner = rightW - cPad * 2;
                _lblOverloadTitle.Location = new Point(cPad, S(12));
                int mGap = S(8);
                int mBtnW = (rInner - mGap * 2) / 3;
                int mBtnWLast = rInner - (mBtnW + mGap) * 2;
                _btnAuto.SetBounds(cPad, S(40), mBtnW, S(34));
                _btnGpu.SetBounds(cPad + mBtnW + mGap, S(40), mBtnW, S(34));
                _btnCpu.SetBounds(cPad + (mBtnW + mGap) * 2, S(40), mBtnWLast, S(34));
                _btnPauseNew.SetBounds(cPad, S(82), rInner, S(34));

                // 2x2 numeric grid
                int halfW = (rInner - S(14)) / 2;
                int col2X = cPad + halfW + S(14);
                int numW = S(66);
                int row1Y = S(126);
                int row2Y = S(158);
                _lblQCap.Location = new Point(cPad, row1Y + S(3));
                _numMaxQueue.SetBounds(cPad + halfW - numW, row1Y, numW, S(25));
                _lblRateCap.Location = new Point(col2X, row1Y + S(3));
                _numRateLimit.SetBounds(col2X + halfW - numW, row1Y, numW, S(25));

                _lblClientCap.Location = new Point(cPad, row2Y + S(3));
                _numMaxClients.SetBounds(cPad + halfW - numW, row2Y, numW, S(25));
                _lblDurCap.Location = new Point(col2X, row2Y + S(3));
                _numMaxDurationMin.SetBounds(col2X + halfW - numW, row2Y, numW, S(25));

                // Apply button sits cleanly in top-right of Overload header (never allocate Font inside Resize!)
                _btnApplyLimits.SetBounds(rightW - cPad - S(126), S(8), S(126), S(26));

                // Inside _cardGdrive
                _lblGdriveTitle.Location = new Point(cPad, S(12));
                _lblGdriveStatus.SetBounds(cPad, S(38), rInner, S(22));
                int gBtnW = (rInner - mGap * 2) / 3;
                int gBtnWLast = rInner - (gBtnW + mGap) * 2;
                _btnConnectGdrive.SetBounds(cPad, S(68), gBtnW, S(34));
                _btnMigrateGdrive.SetBounds(cPad + gBtnW + mGap, S(68), gBtnW, S(34));
                _btnToggleStorage.SetBounds(cPad + (gBtnW + mGap) * 2, S(68), gBtnWLast, S(34));

                // Inside _cardLogs
                _lblLogsTitle.Location = new Point(cPad, S(12));
                _btnClearLogs.SetBounds(rightW - cPad - S(62), S(9), S(62), S(24));
                _txtLogs.SetBounds(cPad, S(40), rInner, Math.Max(S(50), logH - S(54)));
            }
            finally
            {
                ResumeLayout(true);
            }
        }

        private void BuildTray()
        {
            _trayMenu = new ContextMenuStrip();

            _trayStatsItem = new ToolStripMenuItem("連線：0 人 | 快取：0 首");
            _trayStatsItem.Enabled = false;
            _trayMenu.Items.Add(_trayStatsItem);
            _trayMenu.Items.Add(new ToolStripSeparator());

            var openItem = new ToolStripMenuItem("開啟控制台視窗");
            openItem.Font = new Font(openItem.Font, FontStyle.Bold);
            openItem.Click += (s, e) => RestoreFromTray();
            _trayMenu.Items.Add(openItem);

            _trayToggleItem = new ToolStripMenuItem("停止唱K 服務", null, async (s, e) =>
            {
                if (_backendOnline || _starting) await StopBackendAsync();
                else await StartBackendAsync();
            });
            _trayMenu.Items.Add(_trayToggleItem);

            _trayPauseItem = new ToolStripMenuItem("暫停新歌拆軌（僅播快取）", null, async (s, e) => await TogglePauseNewJobsAsync());
            _trayMenu.Items.Add(_trayPauseItem);

            _trayMenu.Items.Add(new ToolStripMenuItem("一鍵自動更新 Chrome 插件", null, async (s, e) => await TriggerAutoReloadExtensionAsync()));
            _trayMenu.Items.Add(new ToolStripMenuItem("從 GitHub 拉取更新並重啟", null, async (s, e) => await CheckAndApplyGitHubUpdateAsync()));
            _trayMenu.Items.Add(new ToolStripMenuItem("YouTube 登入驗證（專用 Firefox）", null, async (s, e) => await OpenYouTubeFirefoxAuthAsync()));

            _trayMenu.Items.Add(new ToolStripSeparator());

            var modeMenu = new ToolStripMenuItem("運算模式");
            _trayModeAuto = new ToolStripMenuItem("動態防爆 VRAM", null, async (s, e) => await SetDeviceModeAsync("auto"));
            _trayModeGpu = new ToolStripMenuItem("強制 GPU", null, async (s, e) => await SetDeviceModeAsync("gpu"));
            _trayModeCpu = new ToolStripMenuItem("純 CPU", null, async (s, e) => await SetDeviceModeAsync("cpu"));
            modeMenu.DropDownItems.AddRange(new ToolStripItem[] { _trayModeAuto, _trayModeGpu, _trayModeCpu });
            _trayMenu.Items.Add(modeMenu);

            _trayMenu.Items.Add(new ToolStripSeparator());
            _trayMenu.Items.Add(new ToolStripMenuItem("邀請碼管理...", null, (s, e) => { RestoreFromTray(); OpenInviteManagerDialog(); }));
            _trayMenu.Items.Add(new ToolStripMenuItem("完全結束", null, (s, e) => QuitApplication()));

            _trayIcon = new NotifyIcon
            {
                Icon = _iconStopped,
                Text = "YouTube 唱K — 啟動中...",
                ContextMenuStrip = _trayMenu,
                Visible = true
            };
            _trayIcon.MouseClick += (s, e) =>
            {
                if (e.Button == MouseButtons.Left)
                {
                    if (Visible && WindowState != FormWindowState.Minimized) MinimizeToTray();
                    else RestoreFromTray();
                }
            };
        }

        private void SetTrayText(string text)
        {
            if (string.IsNullOrEmpty(text)) return;
            _trayIcon.Text = text.Length > 60 ? text.Substring(0, 60) : text;
        }

        private string ReadAdminToken()
        {
            try { if (File.Exists(TokenPath)) return File.ReadAllText(TokenPath, Encoding.UTF8).Trim(); }
            catch { }
            return "";
        }

        private void StartShowEventListener()
        {
            Task.Run(() =>
            {
                while (!_cts.IsCancellationRequested)
                {
                    try
                    {
                        if (_showWindowEvent.WaitOne(500) && !_isExiting && !IsDisposed && IsHandleCreated)
                        {
                            try { _showAckEvent.Set(); } catch { }
                            BeginInvoke((Action)RestoreFromTray);
                        }
                    }
                    catch { break; }
                }
            });
        }

        private void AppendLog(string line)
        {
            if (string.IsNullOrEmpty(line) || IsDisposed || !IsHandleCreated) return;
            // Filter high-frequency 200 OK polling noise so real AI/GDrive/Security logs stay clearly visible
            if ((line.IndexOf("\"GET /api/health", StringComparison.Ordinal) >= 0
                 || line.IndexOf("\"GET /api/admin/activity", StringComparison.Ordinal) >= 0
                 || line.IndexOf("\"POST /api/internal/gateway-telemetry", StringComparison.Ordinal) >= 0)
                && line.IndexOf(" 200 ", StringComparison.Ordinal) >= 0)
            {
                return;
            }
            try
            {
                BeginInvoke((Action)(() =>
                {
                    if (IsDisposed) return;
                    if (_txtLogs.TextLength > 24000) _txtLogs.Text = _txtLogs.Text.Substring(_txtLogs.TextLength - 14000);
                    _txtLogs.AppendText(line + Environment.NewLine);
                }));
            }
            catch { }
        }

        private void SetToggleEnabled(bool enabled)
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((Action)(() => SetToggleEnabled(enabled))); } catch { }
                return;
            }
            if (_btnToggleServer != null && !_btnToggleServer.IsDisposed) _btnToggleServer.Enabled = enabled;
            if (_trayToggleItem != null) _trayToggleItem.Enabled = enabled;
        }

        private async Task<bool> StartBackendAsync()
        {
            if (_transitionInFlight || _isExiting || IsDisposed) return false;
            if (!File.Exists(PythonExe) || !File.Exists(MainPy))
            {
                MessageBox.Show("搵唔到 Backend Python 環境：\n" + PythonExe, "啟動失敗", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return false;
            }

            _transitionInFlight = true;
            long myGen = Interlocked.Increment(ref _lifecycleGen);
            _starting = true;
            _backendOnline = false;
            SetToggleEnabled(false);
            UpdateOfflineUI();

            string spawnErr = null;
            Process launchedProc = null;
            try
            {
                await Task.Run(() =>
                {
                    Process staleProc = null;
                    lock (_procLock)
                    {
                        if (_backendProcess != null)
                        {
                            bool stillAlive = false;
                            try { stillAlive = !_backendProcess.HasExited; } catch { stillAlive = false; }
                            if (stillAlive)
                            {
                                launchedProc = _backendProcess;
                                return;
                            }
                            staleProc = _backendProcess;
                            _backendProcess = null;
                        }
                    }
                    // NEVER call Process.Dispose() while holding _procLock (prevents CLR Exited-event AB-BA deadlock!)
                    if (staleProc != null)
                    {
                        try { staleProc.EnableRaisingEvents = false; } catch { }
                        try { staleProc.Dispose(); } catch { }
                    }

                    // Clear any orphaned Python listener still clinging to port 18765 before spawning fresh uvicorn
                    foreach (int pid in FindListeningPidsOnPort(18765))
                    {
                        try
                        {
                            using (var oldP = Process.GetProcessById(pid))
                            {
                                string pn = (oldP.ProcessName ?? "").ToLowerInvariant();
                                if (pn == "python" || pn == "pythonw" || pn == "uv") KillPidTree(pid);
                            }
                        }
                        catch { }
                    }

                    lock (_recentStartupStderr) { _recentStartupStderr.Clear(); }

                    var psi = new ProcessStartInfo
                    {
                        FileName = PythonExe,
                        Arguments = "-u \"" + MainPy + "\"",
                        WorkingDirectory = BackendDir,
                        UseShellExecute = false,
                        CreateNoWindow = true,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        StandardOutputEncoding = Encoding.UTF8,
                        StandardErrorEncoding = Encoding.UTF8
                    };
                    psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                    psi.EnvironmentVariables["KARAOKE_DEVICE"] = _deviceMode;
                    if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("KARAOKE_MIN_FREE_VRAM_MB")))
                    {
                        psi.EnvironmentVariables["KARAOKE_MIN_FREE_VRAM_MB"] = "2200";
                    }
                    if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("KARAOKE_GATEWAY_URL")))
                    {
                        psi.EnvironmentVariables["KARAOKE_GATEWAY_URL"] = "https://karaoke.xinehub.com";
                    }

                    var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
                    proc.OutputDataReceived += (s, e) =>
                    {
                        if (!string.IsNullOrEmpty(e.Data))
                        {
                            lock (_recentStartupStderr)
                            {
                                if (_recentStartupStderr.Count > 24) _recentStartupStderr.RemoveAt(0);
                                _recentStartupStderr.Add(e.Data);
                            }
                            AppendLog(e.Data);
                        }
                    };
                    proc.ErrorDataReceived += (s, e) =>
                    {
                        if (!string.IsNullOrEmpty(e.Data))
                        {
                            lock (_recentStartupStderr)
                            {
                                if (_recentStartupStderr.Count > 24) _recentStartupStderr.RemoveAt(0);
                                _recentStartupStderr.Add(e.Data);
                            }
                            AppendLog(e.Data);
                        }
                    };
                    proc.Exited += (s, e) =>
                    {
                        bool isCurrent;
                        lock (_procLock)
                        {
                            isCurrent = (_backendProcess == proc);
                            if (isCurrent)
                            {
                                _backendProcess = null;
                                _starting = false;
                                _backendOnline = false;
                            }
                        }
                        if (!isCurrent) return;
                        AppendLog("[System] Backend process exited.");
                        if (!_isExiting && !IsDisposed && IsHandleCreated) BeginInvoke((Action)UpdateOfflineUI);
                    };

                    try
                    {
                        proc.Start();
                        _jobTracker.AddProcess(proc);
                        lock (_procLock) { _backendProcess = proc; }
                        proc.BeginOutputReadLine();
                        proc.BeginErrorReadLine();
                        launchedProc = proc;
                        AppendLog("[System] Backend started (PID " + proc.Id + ").");
                    }
                    catch (Exception ex)
                    {
                        spawnErr = ex.Message;
                        try { proc.EnableRaisingEvents = false; } catch { }
                        try { proc.Dispose(); } catch { }
                    }
                });

                if (spawnErr != null || launchedProc == null)
                {
                    _starting = false;
                    _backendOnline = false;
                    AppendLog("[System] Failed to start backend: " + (spawnErr ?? "unknown error"));
                    UpdateOfflineUI();
                    if (!_isExiting && !IsDisposed)
                    {
                        MessageBox.Show("無法啟動本機唱K 服務：\n\n" + (spawnErr ?? "未知錯誤"), "啟動失敗", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }
                    return false;
                }

                // Re-enable toggle while waiting so user can still cancel startup if desired
                SetToggleEnabled(true);
                _transitionInFlight = false;

                // Actively verify /api/health comes online (up to 25s) so UI updates immediately instead of leaving user guessing
                for (int attempt = 0; attempt < 50 && !_isExiting && !IsDisposed; attempt++)
                {
                    if (Interlocked.Read(ref _lifecycleGen) != myGen) return false;
                    bool exitedEarly = false;
                    try { exitedEarly = launchedProc.HasExited; } catch { exitedEarly = true; }
                    if (exitedEarly)
                    {
                        string tail;
                        lock (_recentStartupStderr) { tail = string.Join(Environment.NewLine, _recentStartupStderr); }
                        _starting = false;
                        _backendOnline = false;
                        UpdateOfflineUI();
                        AppendLog("[System] Backend exited before becoming ready.");
                        if (!_isExiting && !IsDisposed)
                        {
                            MessageBox.Show("唱K 服務啟動中途退出：\n\n" + (string.IsNullOrEmpty(tail) ? "請查看右側系統實時日誌。" : tail), "啟動失敗", MessageBoxButtons.OK, MessageBoxIcon.Error);
                        }
                        return false;
                    }
                    string healthCheck = await HttpRequestAsync("GET", "/api/health", null, 1000, false);
                    if (Interlocked.Read(ref _lifecycleGen) != myGen) return false;
                    if (!string.IsNullOrEmpty(healthCheck))
                    {
                        await PollAllAsync();
                        return _backendOnline;
                    }
                    await Task.Delay(500);
                }

                if (Interlocked.Read(ref _lifecycleGen) == myGen && !_backendOnline)
                {
                    _starting = false;
                    UpdateOfflineUI();
                    AppendLog("[System] Backend startup timed out after 25s.");
                }
                return _backendOnline;
            }
            finally
            {
                _transitionInFlight = false;
                SetToggleEnabled(true);
            }
        }

        private void StartBackend()
        {
            Task<bool> _ignored = StartBackendAsync();
        }

        private List<int> FindListeningPidsOnPort(int port)
        {
            var pids = new List<int>();
            try
            {
                using (var p = Process.Start(new ProcessStartInfo
                {
                    FileName = "netstat",
                    Arguments = "-ano -p TCP",
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true
                }))
                {
                    if (p == null) return pids;
                    var readTask = p.StandardOutput.ReadToEndAsync();
                    if (!p.WaitForExit(2000))
                    {
                        try { p.Kill(); } catch { }
                    }
                    string output = readTask.Wait(1000) ? readTask.Result : "";
                    string suffix = ":" + port;
                    foreach (var rawLine in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
                    {
                        var line = rawLine.Trim();
                        if (!line.StartsWith("TCP", StringComparison.OrdinalIgnoreCase)) continue;
                        var cols = Regex.Split(line, @"\s+");
                        if (cols.Length < 5) continue;
                        if (!cols[1].EndsWith(suffix, StringComparison.Ordinal)) continue;
                        if (!string.Equals(cols[3], "LISTENING", StringComparison.OrdinalIgnoreCase)) continue;
                        int pid;
                        if (int.TryParse(cols[4], out pid) && pid > 0 && !pids.Contains(pid))
                        {
                            pids.Add(pid);
                        }
                    }
                }
            }
            catch { }
            return pids;
        }

        private void KillPidTree(int pid)
        {
            if (pid <= 0) return;
            try
            {
                using (var kill = Process.Start(new ProcessStartInfo
                {
                    FileName = "taskkill",
                    Arguments = "/T /F /PID " + pid,
                    CreateNoWindow = true,
                    UseShellExecute = false
                }))
                {
                    if (kill != null) kill.WaitForExit(3000);
                }
            }
            catch { }
        }

        private async Task StopBackendAsync()
        {
            if (_transitionInFlight) return;
            _transitionInFlight = true;
            Interlocked.Increment(ref _lifecycleGen);
            SetToggleEnabled(false);
            if (_btnToggleServer != null && !_btnToggleServer.IsDisposed)
            {
                _btnToggleServer.Text = "停止中...";
            }
            try
            {
                await Task.Run(() => StopBackendCore());
            }
            finally
            {
                _transitionInFlight = false;
                if (!_isExiting && !IsDisposed)
                {
                    AppendLog("[System] Backend stopped.");
                    UpdateOfflineUI();
                    SetToggleEnabled(true);
                }
            }
        }

        private void StopBackend()
        {
            StopBackendCore();
            AppendLog("[System] Backend stopped.");
            if (!IsDisposed) UpdateOfflineUI();
        }

        private void StopBackendCore()
        {
            // Detach _backendProcess under an O(1) lock BEFORE any network I/O, taskkill, or Dispose!
            // Calling Process.Dispose() while holding _procLock deadlocks against proc.Exited waiting on _procLock.
            Process procToStop = null;
            int procPid = 0;
            lock (_procLock)
            {
                _starting = false;
                _backendOnline = false;
                procToStop = _backendProcess;
                _backendProcess = null;
            }

            if (procToStop != null)
            {
                try { procToStop.EnableRaisingEvents = false; } catch { }
                try { if (!procToStop.HasExited) procPid = procToStop.Id; } catch { }
            }

            try
            {
                var req = (HttpWebRequest)WebRequest.Create(ApiBase + "/api/admin/shutdown");
                req.Method = "POST";
                req.Timeout = 1500;
                req.ReadWriteTimeout = 1500;
                string tok = ReadAdminToken();
                if (!string.IsNullOrEmpty(tok)) req.Headers["X-Admin-Token"] = tok;
                req.ContentLength = 0;
                using (var resp = (HttpWebResponse)req.GetResponse()) { }
                Thread.Sleep(250);
            }
            catch { }

            if (procToStop != null)
            {
                try
                {
                    if (procPid > 0 && !procToStop.HasExited) KillPidTree(procPid);
                }
                catch { }
                finally
                {
                    try { procToStop.Dispose(); } catch { }
                }
            }

            foreach (int pid in FindListeningPidsOnPort(18765))
            {
                try
                {
                    using (var proc = Process.GetProcessById(pid))
                    {
                        string pname = (proc.ProcessName ?? "").ToLowerInvariant();
                        if (pname == "python" || pname == "pythonw" || pname == "uv")
                        {
                            KillPidTree(pid);
                        }
                    }
                }
                catch { }
            }

            // Wait briefly until port 18765 is actually released so an immediate restart never hits Errno 10048
            for (int w = 0; w < 10; w++)
            {
                if (FindListeningPidsOnPort(18765).Count == 0) break;
                Thread.Sleep(150);
            }
        }

        private async Task PollAllAsync()
        {
            if (_pollInFlight || _isExiting || IsDisposed) return;
            _pollInFlight = true;
            long pollGen = Interlocked.Read(ref _lifecycleGen);
            try
            {
                string healthRaw = await HttpRequestAsync("GET", "/api/health", null, 1800, false);
                if (Interlocked.Read(ref _lifecycleGen) != pollGen || _isExiting || IsDisposed) return;
                if (healthRaw == null)
                {
                    _backendOnline = false;
                    UpdateOfflineUI();
                    return;
                }

                var h = _json.Deserialize<Dictionary<string, object>>(healthRaw);
                if (h == null || Convert.ToString(h["status"]) != "ok")
                {
                    _backendOnline = false;
                    UpdateOfflineUI();
                    return;
                }

                if (Interlocked.Read(ref _lifecycleGen) != pollGen || _isExiting || IsDisposed) return;
                _backendOnline = true;
                _starting = false;
                _deviceMode = GetStr(h, "device_mode", "auto");
                _storageMode = GetStr(h, "storage_mode", "local");
                _gdriveConnected = GetBool(h, "gdrive_connected");
                _pauseNewJobs = GetBool(h, "pause_new_jobs");

                int activeClients = GetInt(h, "active_clients");
                int activeSinging = GetInt(h, "active_singing");
                int uniqueUsers = GetInt(h, "unique_users", activeClients);
                int gwClients = GetInt(h, "gateway_clients");
                int localClients = GetInt(h, "local_clients");
                int roomCount = GetInt(h, "room_count");
                bool gwOnline = GetBool(h, "gateway_online");
                int queueCount = GetInt(h, "queue_count");
                int cacheCount = GetInt(h, "cache_count");
                double localMb = GetDbl(h, "local_cache_mb");
                double gdriveMb = GetDbl(h, "gdrive_cache_mb");
                double freeVram = GetDbl(h, "vram_free_mb");
                double totalVram = GetDbl(h, "vram_total_mb");
                string gpuName = GetStr(h, "gpu_name", "");

                if (!_limitsInitialized)
                {
                    _limitsInitialized = true;
                    _numMaxQueue.Value = Math.Max(1, Math.Min(20, GetInt(h, "max_queue_size", 3)));
                    _numRateLimit.Value = Math.Max(1, Math.Min(50, GetInt(h, "rate_limit_per_10min", 5)));
                    _numMaxClients.Value = Math.Max(5, Math.Min(500, GetInt(h, "max_clients", 100)));
                    _numMaxDurationMin.Value = Math.Max(1, Math.Min(180, GetInt(h, "max_video_duration_min", 15)));
                }

                _lblStatusPill.Text = "● 運行中";
                _lblStatusPill.BackColor = StudioTheme.AccentGreen;
                _lblStatusPill.ForeColor = Color.White;
                string shortGpu = string.IsNullOrEmpty(gpuName) ? "CPU 模式" : gpuName.Replace("NVIDIA GeForce ", "");
                _lblNodeSubtitle.Text = string.Format(
                    "{0} · NAS 公網遙測：{1}",
                    shortGpu,
                    gwOnline ? "已同步" : "等待 NAS 連線"
                );

                _btnToggleServer.Text = "停止唱K 服務";
                _btnToggleServer.BackColor = StudioTheme.AccentRed;
                _btnToggleServer.ForeColor = Color.White;
                _trayToggleItem.Text = "停止唱K 服務";
                _trayIcon.Icon = _iconRunning;

                _lblUsersNum.Text = (uniqueUsers > 0 && uniqueUsers != activeClients)
                    ? string.Format("{0} 人 ({1} 連線)", uniqueUsers, activeClients)
                    : string.Format("{0} 人", activeClients);
                _lblUsersSub.Text = string.Format("{0} 唱K · 公網 {1} / 本機 {2}", activeSinging, gwClients, localClients);

                _lblJobsNum.Text = (queueCount > 0 || roomCount > 0)
                    ? string.Format("{0} 排隊 · {1} K房", queueCount, roomCount)
                    : "待機中";
                _lblJobsSub.Text = _pauseNewJobs ? "已暫停新歌拆軌" : "接受新歌拆軌中";

                _lblCacheNum.Text = cacheCount + " 首";
                _lblCacheSub.Text = _gdriveConnected
                    ? string.Format("GDrive {0:F2} GB · 本地 {1:F0} MB", gdriveMb / 1024.0, localMb)
                    : string.Format("本地 {0:F1} MB", localMb);

                _lblVramNum.Text = totalVram > 0 ? string.Format("{0:F1} GB", freeVram / 1024.0) : "CPU";
                _lblVramSub.Text = totalVram > 0
                    ? string.Format("可用 / {0:F0} GB · 主服務 0 MB", totalVram / 1024.0)
                    : "無 CUDA 顯卡";

                bool migRunning = GetBool(h, "migration_running");
                string migMsg = GetStr(h, "migration_message", "");

                if (migRunning)
                {
                    _lblGdriveStatus.Text = string.IsNullOrEmpty(migMsg) ? "正在遷移上 Google Drive..." : migMsg;
                    _lblGdriveStatus.ForeColor = StudioTheme.AccentAmberBright;
                    _btnMigrateGdrive.Enabled = false;
                    _btnMigrateGdrive.Text = "遷移中...";
                }
                else
                {
                    _lblGdriveStatus.Text = _gdriveConnected
                        ? (_storageMode == "gdrive" ? "雲端模式已啟用（0 本地佔用）" : "Google Drive 已連接（本地優先）")
                        : "Google Drive 未連接";
                    _lblGdriveStatus.ForeColor = _gdriveConnected ? StudioTheme.AccentGreenBright : StudioTheme.TextMuted;
                    _btnMigrateGdrive.Enabled = _gdriveConnected && localMb > 0;
                    _btnMigrateGdrive.Text = localMb > 0 ? "遷移上雲端" : "已全部上雲端";
                }
                _btnConnectGdrive.Text = _gdriveConnected ? "重新同步 Drive" : "連接 Drive";
                _btnToggleStorage.Enabled = _gdriveConnected;
                _btnToggleStorage.Text = _storageMode == "gdrive" ? "雲端模式" : "本地模式";

                _btnPauseNew.Text = _pauseNewJobs ? "已暫停新拆歌（僅播快取）" : "接受新歌拆軌中";
                _btnPauseNew.BackColor = _pauseNewJobs ? StudioTheme.AccentAmber : StudioTheme.AccentGreen;
                _trayPauseItem.Text = _pauseNewJobs ? "恢復接受新歌拆軌" : "暫停新歌拆軌（僅播快取）";

                _trayStatsItem.Text = string.Format("連線：{0} 人 | 唱K：{1} | 快取：{2} 首", activeClients, activeSinging, cacheCount);
                SetTrayText(string.Format("YouTube 唱K — {0} 人在線 · {1} 唱K · {2} 首", activeClients, activeSinging, cacheCount));
                UpdateModeButtons();

                // Poll rich live activity feed (strip volatile idle_sec so ListView never flickers/loses selection every 2.5s!)
                string actRaw = await HttpRequestAsync("GET", "/api/admin/activity", null, 2000, true);
                if (IsDisposed) return;
                if (actRaw != null)
                {
                    string stableActSig = Regex.Replace(actRaw, @"""idle_sec""\s*:\s*\d+", @"""idle_sec"":0");
                    if (stableActSig != _lastActivitySig)
                    {
                        _lastActivitySig = stableActSig;
                        PopulateActivityList(actRaw);
                    }
                }

                // Refresh cached songs list ONLY when catalog_version changes
                string catVer = GetStr(h, "catalog_version", "");
                if (string.IsNullOrEmpty(_lastCatalogVersion) || string.IsNullOrEmpty(catVer) || catVer != _lastCatalogVersion)
                {
                    string cacheRaw = await HttpRequestAsync("GET", "/api/cache?limit=500", null, 3000, false);
                    if (cacheRaw != null)
                    {
                        _lastCatalogVersion = catVer;
                        if (cacheRaw != _lastCacheSig)
                        {
                            _lastCacheSig = cacheRaw;
                            PopulateSongsList(cacheRaw);
                        }
                    }
                }
            }
            catch { }
            finally
            {
                _pollInFlight = false;
            }
        }

        private void PopulateActivityList(string actRaw)
        {
            try
            {
                var doc = _json.Deserialize<Dictionary<string, object>>(actRaw);
                if (doc == null) return;

                var jobs = doc.ContainsKey("jobs") ? doc["jobs"] as ArrayList : null;
                var rooms = doc.ContainsKey("rooms") ? doc["rooms"] as ArrayList : null;
                var sessions = doc.ContainsKey("sessions") ? doc["sessions"] as ArrayList : null;

                int singingCnt = GetInt(doc, "active_singing");
                int jobCnt = jobs != null ? jobs.Count : 0;
                int roomCnt = rooms != null ? rooms.Count : 0;

                if (singingCnt > 0 || jobCnt > 0 || roomCnt > 0)
                {
                    var parts = new List<string>();
                    if (singingCnt > 0) parts.Add(singingCnt + " 唱緊");
                    if (jobCnt > 0) parts.Add(jobCnt + " 任務");
                    if (roomCnt > 0) parts.Add(roomCnt + " K房");
                    _lblActivityBadge.Text = string.Join(" · ", parts);
                    _lblActivityBadge.ForeColor = StudioTheme.AccentGreenBright;
                    _lblActivityBadge.BackColor = Color.FromArgb(20, 48, 32);
                }
                else
                {
                    _lblActivityBadge.Text = "目前待機";
                    _lblActivityBadge.ForeColor = StudioTheme.TextMuted;
                    _lblActivityBadge.BackColor = StudioTheme.SurfaceBg;
                }

                _lvActivity.BeginUpdate();
                _lvActivity.Items.Clear();

                // 1) Active Separation & Lyrics Jobs first
                if (jobs != null)
                {
                    foreach (var obj in jobs)
                    {
                        var j = obj as Dictionary<string, object>;
                        if (j == null) continue;
                        string kind = GetStr(j, "kind", "separate");
                        string vid = GetStr(j, "video_id", "");
                        string title = GetStr(j, "title", vid);
                        int prog = GetInt(j, "progress", 0);
                        string stage = GetStr(j, "stage_text", "處理中");
                        string statusLabel = kind == "lyrics"
                            ? string.Format("♪ 歌詞 {0}%", prog)
                            : string.Format("⚙ 拆軌 {0}%", prog);

                        var lvi = new ListViewItem(statusLabel);
                        lvi.ForeColor = StudioTheme.AccentSky;
                        lvi.Font = _fontListBold;
                        lvi.SubItems.Add(title);
                        lvi.SubItems.Add("AI 引擎");
                        lvi.SubItems.Add(stage);
                        lvi.SubItems[2].ForeColor = StudioTheme.TextMuted;
                        lvi.SubItems[3].ForeColor = StudioTheme.AccentSky;
                        lvi.Tag = vid;
                        _lvActivity.Items.Add(lvi);
                    }
                }

                // 2) Active Party Rooms
                if (rooms != null)
                {
                    foreach (var obj in rooms)
                    {
                        var r = obj as Dictionary<string, object>;
                        if (r == null) continue;
                        string code = GetStr(r, "code", "");
                        string src = GetStr(r, "source", "本機");
                        string curTitle = GetStr(r, "current_title", "");
                        string curVid = GetStr(r, "current_video_id", "");
                        int peers = GetInt(r, "peer_count", 0);
                        int qlen = GetInt(r, "queue_len", 0);
                        string fmtCode = code.Length == 6 ? (code.Substring(0, 3) + " " + code.Substring(3)) : code;
                        string desc = string.IsNullOrEmpty(curTitle)
                            ? string.Format("K 房 {0}（待機點歌中）", fmtCode)
                            : string.Format("K 房 {0} · {1}", fmtCode, curTitle);

                        var lvi = new ListViewItem("● K 房");
                        lvi.ForeColor = StudioTheme.AccentViolet;
                        lvi.Font = _fontListBold;
                        lvi.SubItems.Add(desc);
                        lvi.SubItems.Add(src);
                        lvi.SubItems.Add(string.Format("{0} 人在房 · 排隊 {1}", peers, qlen));
                        lvi.SubItems[2].ForeColor = StudioTheme.TextMuted;
                        lvi.SubItems[3].ForeColor = StudioTheme.TextSecondary;
                        lvi.Tag = curVid;
                        _lvActivity.Items.Add(lvi);
                    }
                }

                // 3) Live Singing / Browsing Sessions
                if (sessions != null)
                {
                    foreach (var obj in sessions)
                    {
                        var s = obj as Dictionary<string, object>;
                        if (s == null) continue;
                        bool singing = GetBool(s, "singing");
                        string vid = GetStr(s, "video_id", "");
                        string title = GetStr(s, "title", "");
                        string src = GetStr(s, "source", "本機");
                        string ipMasked = GetStr(s, "ip_masked", "");
                        int idleSec = GetInt(s, "idle_sec", 0);

                        string displaySong = !string.IsNullOrEmpty(title)
                            ? title
                            : (!string.IsNullOrEmpty(vid) ? ("YouTube: " + vid) : "瀏覽歌庫 / 首頁中");
                        string statusTxt = singing ? "● 唱緊 K" : "○ 在線中";
                        string detailTxt = string.IsNullOrEmpty(ipMasked)
                            ? (idleSec <= 5 ? "剛剛活躍" : (idleSec + " 秒前"))
                            : string.Format("{0} · {1}s", ipMasked, idleSec);

                        var lvi = new ListViewItem(statusTxt);
                        lvi.ForeColor = singing ? StudioTheme.AccentGreenBright : StudioTheme.TextMuted;
                        if (singing) lvi.Font = _fontListBold;
                        lvi.SubItems.Add(displaySong);
                        lvi.SubItems.Add(src);
                        lvi.SubItems.Add(detailTxt);
                        lvi.SubItems[1].ForeColor = singing ? StudioTheme.TextPrimary : StudioTheme.TextSecondary;
                        lvi.SubItems[2].ForeColor = src == "公網" ? StudioTheme.AccentSky : StudioTheme.TextMuted;
                        lvi.SubItems[3].ForeColor = StudioTheme.TextMuted;
                        lvi.Tag = vid;
                        _lvActivity.Items.Add(lvi);
                    }
                }

                if (_lvActivity.Items.Count == 0)
                {
                    var empty = new ListViewItem("—");
                    empty.ForeColor = StudioTheme.TextMuted;
                    empty.SubItems.Add("目前無人唱緊歌，亦無進行中任務（有新連線會即時顯示）");
                    empty.SubItems.Add("待機");
                    empty.SubItems.Add("每 2.5 秒更新");
                    empty.SubItems[1].ForeColor = StudioTheme.TextMuted;
                    empty.SubItems[2].ForeColor = StudioTheme.TextMuted;
                    empty.SubItems[3].ForeColor = StudioTheme.TextMuted;
                    empty.Tag = "";
                    _lvActivity.Items.Add(empty);
                }

                _lvActivity.EndUpdate();
            }
            catch { }
        }

        private void PopulateSongsList(string cacheRaw)
        {
            try
            {
                var doc = _json.Deserialize<Dictionary<string, object>>(cacheRaw);
                if (doc == null || !doc.ContainsKey("items")) return;
                var items = doc["items"] as ArrayList;
                if (items == null) return;

                var list = new List<SongEntry>(items.Count);
                foreach (var obj in items)
                {
                    var d = obj as Dictionary<string, object>;
                    if (d == null) continue;
                    string vid = GetStr(d, "video_id", "");
                    string mode = GetStr(d, "mode", "pure");
                    string title = GetStr(d, "title", vid);
                    string storage = GetStr(d, "storage", "local");
                    double sizeMb = GetDbl(d, "size_mb");
                    string url = GetStr(d, "url", "https://www.youtube.com/watch?v=" + vid);
                    list.Add(new SongEntry
                    {
                        VideoId = vid,
                        Mode = mode,
                        Title = title,
                        Storage = storage,
                        SizeMb = sizeMb,
                        Url = url
                    });
                }
                _allCachedSongs = list;
                RenderFilteredSongs();
            }
            catch { }
        }

        private void RenderFilteredSongs()
        {
            string q = (_txtSongFilter != null ? _txtSongFilter.Text : "") ?? "";
            q = q.Trim();

            string prevKey = _lvSongs.SelectedItems.Count > 0 ? Convert.ToString(_lvSongs.SelectedItems[0].Tag) : null;
            _lvSongs.BeginUpdate();
            _lvSongs.Items.Clear();

            int shown = 0;
            foreach (var s in _allCachedSongs)
            {
                if (!string.IsNullOrEmpty(q))
                {
                    bool match = (s.Title != null && s.Title.IndexOf(q, StringComparison.OrdinalIgnoreCase) >= 0)
                              || (s.VideoId != null && s.VideoId.IndexOf(q, StringComparison.OrdinalIgnoreCase) >= 0);
                    if (!match) continue;
                }
                var lvi = new ListViewItem(s.Title);
                lvi.ForeColor = StudioTheme.TextPrimary;
                lvi.SubItems.Add(s.Storage == "gdrive" ? "GDrive" : "本地");
                lvi.SubItems.Add(string.Format("{0:F1} MB", s.SizeMb));
                lvi.SubItems.Add(s.VideoId);
                lvi.SubItems[1].ForeColor = s.Storage == "gdrive" ? StudioTheme.AccentGreenBright : StudioTheme.AccentAmberBright;
                lvi.SubItems[2].ForeColor = StudioTheme.TextMuted;
                lvi.SubItems[3].ForeColor = StudioTheme.TextMuted;
                lvi.Tag = s.VideoId + "|" + s.Mode + "|" + s.Url;
                _lvSongs.Items.Add(lvi);
                shown++;

                if (prevKey != null && Convert.ToString(lvi.Tag) == prevKey)
                {
                    lvi.Selected = true;
                }
            }
            _lvSongs.EndUpdate();

            if (_lblSongsCount != null)
            {
                _lblSongsCount.Text = string.IsNullOrEmpty(q)
                    ? string.Format("共 {0} 首 · 搜尋:", _allCachedSongs.Count)
                    : string.Format("符合 {0}/{1} 首:", shown, _allCachedSongs.Count);
            }
        }

        private void UpdateOfflineUI()
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                try { BeginInvoke((Action)UpdateOfflineUI); } catch { }
                return;
            }
            if (_starting)
            {
                _lblStatusPill.Text = "● 啟動中";
                _lblStatusPill.BackColor = StudioTheme.AccentAmber;
                _lblNodeSubtitle.Text = "正在啟動本機 AI 後端服務...";
                _btnToggleServer.Text = "取消啟動";
                _btnToggleServer.BackColor = StudioTheme.AccentAmber;
                _btnToggleServer.ForeColor = Color.White;
                _trayToggleItem.Text = "取消啟動";
                _trayIcon.Icon = _iconStopped;
                SetTrayText("YouTube 唱K — 啟動中...");
            }
            else
            {
                _lblStatusPill.Text = "● 已停止";
                _lblStatusPill.BackColor = StudioTheme.BtnNeutral;
                _lblNodeSubtitle.Text = "本機 AI 引擎已停止（NAS 歌庫仍 24/7 運作）";
                _btnToggleServer.Text = "啟動唱K 服務";
                _btnToggleServer.BackColor = StudioTheme.AccentWhite;
                _btnToggleServer.ForeColor = Color.FromArgb(12, 12, 16);
                _trayToggleItem.Text = "啟動唱K 服務";
                _trayIcon.Icon = _iconStopped;
                _lblUsersNum.Text = "0 人";
                _lblUsersSub.Text = "服務已停止";
                _lblJobsNum.Text = "已停止";
                _lblJobsSub.Text = "點擊啟動恢復 AI 拆軌";
                _trayStatsItem.Text = "服務已停止";
                SetTrayText("YouTube 唱K — 已停止");
            }
            UpdateModeButtons();
        }

        private void UpdateModeButtons()
        {
            SetModeBtnStyle(_btnAuto, _deviceMode == "auto");
            SetModeBtnStyle(_btnGpu, _deviceMode == "gpu");
            SetModeBtnStyle(_btnCpu, _deviceMode == "cpu");
            if (_trayModeAuto != null) _trayModeAuto.Checked = _deviceMode == "auto";
            if (_trayModeGpu != null) _trayModeGpu.Checked = _deviceMode == "gpu";
            if (_trayModeCpu != null) _trayModeCpu.Checked = _deviceMode == "cpu";
        }

        private void SetModeBtnStyle(Button btn, bool selected)
        {
            btn.BackColor = selected ? StudioTheme.AccentWhite : StudioTheme.BtnNeutral;
            btn.ForeColor = selected ? Color.FromArgb(12, 12, 16) : StudioTheme.TextPrimary;
            btn.Font = selected ? _fontModeActive : _fontModeNormal;
        }

        private async Task SetDeviceModeAsync(string mode)
        {
            _deviceMode = mode;
            UpdateModeButtons();
            if (_backendOnline)
            {
                await HttpRequestAsync("POST", "/api/settings", "{\"device_mode\":\"" + mode + "\"}", 2500, true);
                await PollAllAsync();
            }
        }

        private async Task TogglePauseNewJobsAsync()
        {
            if (!_backendOnline) return;
            bool next = !_pauseNewJobs;
            await HttpRequestAsync("POST", "/api/settings", "{\"pause_new_jobs\":" + (next ? "true" : "false") + "}", 2500, true);
            await PollAllAsync();
        }

        private async Task ApplyOverloadLimitsAsync()
        {
            if (!_backendOnline) return;
            string payload = string.Format(
                "{{\"max_queue_size\":{0},\"rate_limit_per_10min\":{1},\"max_clients\":{2},\"max_video_duration_min\":{3}}}",
                (int)_numMaxQueue.Value,
                (int)_numRateLimit.Value,
                (int)_numMaxClients.Value,
                (int)_numMaxDurationMin.Value
            );
            string resp = await HttpRequestAsync("POST", "/api/settings", payload, 2500, true);
            if (resp != null)
            {
                _btnApplyLimits.Text = "已套用 ✓";
                await Task.Delay(1200);
                _btnApplyLimits.Text = "套用限流設定";
                await PollAllAsync();
            }
        }

        private async Task TriggerAutoReloadExtensionAsync()
        {
            if (!_backendOnline)
            {
                MessageBox.Show("請先啟動唱K 服務。", "提示", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            _btnAutoUpdateExt.Enabled = false;
            _btnAutoUpdateExt.Text = "通知中...";
            string resp = await HttpRequestAsync("POST", "/api/admin/reload-extension", "{}", 3000, true);
            await Task.Delay(1200);
            _btnAutoUpdateExt.Text = resp != null ? "已更新 ✓" : "更新失敗";
            await Task.Delay(1500);
            _btnAutoUpdateExt.Text = "更新插件";
            _btnAutoUpdateExt.Enabled = true;
        }

        private string FindGitExe()
        {
            string[] candidates =
            {
                @"C:\Program Files\Git\cmd\git.exe",
                @"C:\Program Files (x86)\Git\cmd\git.exe",
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Programs\Git\cmd\git.exe")
            };
            foreach (var c in candidates)
            {
                if (File.Exists(c)) return c;
            }
            return "git";
        }

        private bool RunGitCommand(string gitExe, string args, int timeoutMs, out string stdout, out string stderr)
        {
            stdout = "";
            stderr = "";
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = gitExe,
                    Arguments = args,
                    WorkingDirectory = ProjectRoot,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };
                psi.EnvironmentVariables["GIT_TERMINAL_PROMPT"] = "0";
                using (var p = Process.Start(psi))
                {
                    if (p == null) return false;
                    var outTask = p.StandardOutput.ReadToEndAsync();
                    var errTask = p.StandardError.ReadToEndAsync();
                    if (!p.WaitForExit(timeoutMs))
                    {
                        try { p.Kill(); } catch { }
                        stderr = "git timed out";
                        return false;
                    }
                    stdout = (outTask.Wait(1000) ? outTask.Result : "").Trim();
                    stderr = (errTask.Wait(1000) ? errTask.Result : "").Trim();
                    return p.ExitCode == 0;
                }
            }
            catch (Exception ex)
            {
                stderr = ex.Message;
                return false;
            }
        }

        private sealed class GitSyncResult
        {
            public bool Ok;
            public bool Updated;
            public bool TrayAppChanged;
            public string BeforeSha;
            public string AfterSha;
            public string Detail;
        }

        private Task<GitSyncResult> SyncRepoFromGitHubAsync(int pullTimeoutMs = 15000)
        {
            return Task.Run(() =>
            {
                var res = new GitSyncResult();
                try
                {
                    if (!Directory.Exists(Path.Combine(ProjectRoot, ".git")))
                    {
                        res.Detail = "非 Git 專案資料夾，略過自動更新";
                        return res;
                    }
                    string gitExe = FindGitExe();
                    string outTxt, errTxt;
                    if (!RunGitCommand(gitExe, "rev-parse --short HEAD", 4000, out outTxt, out errTxt))
                    {
                        res.Detail = "搵唔到 git 或無法讀取版本：" + errTxt;
                        return res;
                    }
                    res.BeforeSha = outTxt;

                    if (!RunGitCommand(gitExe, "pull --ff-only origin main", pullTimeoutMs, out outTxt, out errTxt))
                    {
                        res.Detail = string.IsNullOrEmpty(errTxt) ? outTxt : errTxt;
                        return res;
                    }

                    string afterSha, errAfter;
                    RunGitCommand(gitExe, "rev-parse --short HEAD", 4000, out afterSha, out errAfter);
                    res.AfterSha = afterSha;
                    res.Ok = true;
                    res.Updated = !string.IsNullOrEmpty(res.BeforeSha) && !string.IsNullOrEmpty(res.AfterSha)
                                  && !string.Equals(res.BeforeSha, res.AfterSha, StringComparison.OrdinalIgnoreCase);
                    res.Detail = outTxt;

                    if (res.Updated)
                    {
                        string diffOut, diffErr;
                        if (RunGitCommand(gitExe, "diff --name-only " + res.BeforeSha + " " + res.AfterSha, 4000, out diffOut, out diffErr))
                        {
                            res.TrayAppChanged = diffOut.IndexOf("tray-app/TrayApp.cs", StringComparison.OrdinalIgnoreCase) >= 0;
                        }
                    }
                }
                catch (Exception ex)
                {
                    res.Detail = ex.Message;
                }
                return res;
            });
        }

        private async Task AutoSyncOnStartupAsync()
        {
            if (_updateInFlight) return;
            _updateInFlight = true;
            try
            {
                if (_lblStatusPill != null && !IsDisposed)
                {
                    _lblStatusPill.Text = "更新檢查";
                    _lblStatusPill.BackColor = StudioTheme.BtnNeutral;
                }
                if (_btnCheckUpdate != null && !IsDisposed) _btnCheckUpdate.Enabled = false;
                AppendLog("[Update] Checking GitHub (origin/main) before starting backend...");
                var res = await SyncRepoFromGitHubAsync(8000);
                if (res.Ok && res.Updated)
                {
                    AppendLog("[Update] Pulled latest GitHub commit (" + res.BeforeSha + " -> " + res.AfterSha + ").");
                }
                else if (res.Ok)
                {
                    AppendLog("[Update] Already up to date (" + res.AfterSha + ").");
                }
                else
                {
                    AppendLog("[Update] Skipped auto-update: " + res.Detail);
                }
            }
            finally
            {
                _updateInFlight = false;
                if (_btnCheckUpdate != null && !IsDisposed) _btnCheckUpdate.Enabled = true;
            }
        }

        private async Task CheckAndApplyGitHubUpdateAsync()
        {
            if (_updateInFlight) return;
            _updateInFlight = true;
            if (_btnCheckUpdate != null && !IsDisposed)
            {
                _btnCheckUpdate.Enabled = false;
                _btnCheckUpdate.Text = "拉取中...";
            }
            try
            {
                AppendLog("[Update] Pulling latest code from GitHub (origin/main)...");
                var res = await SyncRepoFromGitHubAsync();
                if (!res.Ok)
                {
                    AppendLog("[Update] Pull failed: " + res.Detail);
                    if (_btnCheckUpdate != null && !IsDisposed) _btnCheckUpdate.Text = "更新失敗";
                    MessageBox.Show("無法自動從 GitHub 拉取更新（可能冇網絡或本地有未提交改動）：\n\n" + res.Detail, "檢查更新", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                if (!res.Updated)
                {
                    AppendLog("[Update] Already on latest commit (" + res.AfterSha + ").");
                    if (_btnCheckUpdate != null && !IsDisposed) _btnCheckUpdate.Text = "最新版 ✓";
                    await Task.Delay(1800);
                    return;
                }

                AppendLog("[Update] Updated local repo (" + res.BeforeSha + " -> " + res.AfterSha + ").");
                bool shouldRestart = _backendOnline || _starting;
                if (shouldRestart)
                {
                    int activeSinging = 0;
                    int queueCount = 0;
                    try
                    {
                        string healthJson = await HttpRequestAsync("GET", "/api/health", null, 2000, false);
                        if (!string.IsNullOrEmpty(healthJson))
                        {
                            var hd = _json.Deserialize<Dictionary<string, object>>(healthJson);
                            if (hd != null)
                            {
                                activeSinging = GetInt(hd, "active_singing", 0);
                                queueCount = GetInt(hd, "queue_count", 0);
                            }
                        }
                    }
                    catch { }

                    if (activeSinging > 0 || queueCount > 0)
                    {
                        var dr = MessageBox.Show(
                            "已拉取最新版本 (" + res.AfterSha + ")！\n目前有 " + activeSinging + " 人唱緊 K / " + queueCount + " 首排隊中，要即時重啟後端定等唱完先？",
                            "確認重啟後端",
                            MessageBoxButtons.YesNo,
                            MessageBoxIcon.Question
                        );
                        if (dr != DialogResult.Yes)
                        {
                            if (_btnCheckUpdate != null && !IsDisposed) _btnCheckUpdate.Text = "待重啟";
                            await Task.Delay(2000);
                            return;
                        }
                    }

                    if (_btnCheckUpdate != null && !IsDisposed) _btnCheckUpdate.Text = "重啟中...";
                    await StopBackendAsync();
                    await Task.Delay(400);
                    bool becameOnline = await StartBackendAsync();
                    await PollAllAsync();
                    if (becameOnline || _backendOnline)
                    {
                        await HttpRequestAsync("POST", "/api/admin/reload-extension", "{}", 2500, true);
                    }
                }
                else
                {
                    await StartBackendAsync();
                }

                if (_btnCheckUpdate != null && !IsDisposed) _btnCheckUpdate.Text = "已更新 ✓";
                if (res.TrayAppChanged)
                {
                    MessageBox.Show("後端同插件已自動更新至 " + res.AfterSha + "！\n留意今次 TrayApp.cs 本身有改動，如有需要可再重編一次 .exe。", "更新完成", MessageBoxButtons.OK, MessageBoxIcon.Information);
                }
                await Task.Delay(1800);
            }
            finally
            {
                _updateInFlight = false;
                if (_btnCheckUpdate != null && !IsDisposed)
                {
                    _btnCheckUpdate.Text = "檢查更新";
                    _btnCheckUpdate.Enabled = true;
                }
            }
        }

        private string FindFirefoxExe()
        {
            string[] candidates =
            {
                @"C:\Program Files\Mozilla Firefox\firefox.exe",
                @"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Microsoft\WindowsApps\firefox.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Mozilla Firefox\firefox.exe")
            };
            foreach (var c in candidates)
            {
                if (File.Exists(c)) return c;
            }
            return null;
        }

        private void RefreshYouTubeAuthButton()
        {
            if (_btnYoutubeAuth == null || IsDisposed) return;
            bool hasCookies = File.Exists(Path.Combine(FirefoxProfileDir, "cookies.sqlite"))
                           || File.Exists(Path.Combine(BackendDir, "cookies.txt"));
            _btnYoutubeAuth.Text = hasCookies ? "YouTube 已驗證 ✓" : "YouTube 驗證";
            _btnYoutubeAuth.BackColor = hasCookies ? Color.FromArgb(20, 68, 40) : StudioTheme.BtnNeutral;
            _btnYoutubeAuth.ForeColor = hasCookies ? StudioTheme.AccentGreenBright : StudioTheme.TextPrimary;
        }

        private async Task OpenYouTubeFirefoxAuthAsync()
        {
            string ff = FindFirefoxExe();
            if (string.IsNullOrEmpty(ff))
            {
                MessageBox.Show("搵唔到 Firefox，請先安裝 Mozilla Firefox（不會影響你原本的 Chrome）。", "未安裝 Firefox", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            try
            {
                Directory.CreateDirectory(FirefoxProfileDir);
                _btnYoutubeAuth.Enabled = false;
                _btnYoutubeAuth.Text = "登入完請關閉...";

                await Task.Run(() =>
                {
                    var p = Process.Start(new ProcessStartInfo
                    {
                        FileName = ff,
                        Arguments = "-no-remote -profile \"" + FirefoxProfileDir + "\" \"https://www.youtube.com\"",
                        UseShellExecute = false
                    });
                    if (p != null) p.WaitForExit();
                });
            }
            catch (Exception ex)
            {
                AppendLog("[YouTube Auth] Firefox error: " + ex.Message);
            }
            finally
            {
                _btnYoutubeAuth.Enabled = true;
                RefreshYouTubeAuthButton();
            }
        }

        private string FindRcloneExe()
        {
            string[] roots =
            {
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Microsoft\WinGet\Links"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), @"Microsoft\WinGet\Packages"),
                @"C:\Program Files\rclone"
            };
            foreach (var r in roots)
            {
                if (!Directory.Exists(r)) continue;
                string direct = Path.Combine(r, "rclone.exe");
                if (File.Exists(direct)) return direct;
                try
                {
                    var found = Directory.GetFiles(r, "rclone.exe", SearchOption.AllDirectories);
                    if (found.Length > 0) return found[0];
                }
                catch { }
            }
            return "rclone.exe";
        }

        private async Task ConnectGoogleDriveAsync()
        {
            if (_gdriveConnected)
            {
                _btnConnectGdrive.Enabled = false;
                _btnConnectGdrive.Text = "同步中...";
                await HttpRequestAsync("POST", "/api/admin/gdrive/sync", "{}", 30000, true);
                _lastCacheSig = ""; _lastCatalogVersion = "";
                await PollAllAsync();
                _btnConnectGdrive.Enabled = true;
                return;
            }

            string rclone = FindRcloneExe();
            _btnConnectGdrive.Enabled = false;
            _btnConnectGdrive.Text = "授權中...";

            await Task.Run(() =>
            {
                try
                {
                    using (var p = Process.Start(new ProcessStartInfo
                    {
                        FileName = rclone,
                        Arguments = "config create ytkaraoke_gdrive drive scope=drive.file",
                        UseShellExecute = false,
                        CreateNoWindow = true
                    }))
                    {
                        if (p != null)
                        {
                            _jobTracker.AddProcess(p);
                            p.WaitForExit(180000);
                        }
                    }
                }
                catch (Exception ex)
                {
                    AppendLog("[GDrive] Auth error: " + ex.Message);
                }
            });

            if (IsDisposed) return;
            await HttpRequestAsync("POST", "/api/admin/gdrive/sync", "{}", 30000, true);
            if (IsDisposed) return;
            _lastCacheSig = ""; _lastCatalogVersion = "";
            await PollAllAsync();
            if (IsDisposed) return;
            _btnConnectGdrive.Enabled = true;

            if (_gdriveConnected)
            {
                var ans = MessageBox.Show(
                    "Google Drive 連接成功！（只限存取本程式建立嘅伴奏資料夾）\n\n要唔要即刻將現有本地快取歌曲全部遷移上 Google Drive 並釋放本地硬碟空間？",
                    "Google Drive 已連接",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Information
                );
                if (ans == DialogResult.Yes)
                {
                    await MigrateToGdriveAsync();
                }
            }
        }

        private async Task MigrateToGdriveAsync()
        {
            if (!_backendOnline || !_gdriveConnected) return;
            _btnMigrateGdrive.Enabled = false;
            _btnMigrateGdrive.Text = "啟動遷移...";
            string resp = await HttpRequestAsync("POST", "/api/admin/gdrive/migrate", "{}", 10000, true);
            if (IsDisposed) return;
            if (resp == null)
            {
                MessageBox.Show("啟動遷移失敗，請查看右側「系統實時日誌」。", "錯誤", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                if (!IsDisposed)
                {
                    _btnMigrateGdrive.Enabled = true;
                    _btnMigrateGdrive.Text = "遷移上雲端";
                }
                return;
            }
            _lastCacheSig = ""; _lastCatalogVersion = "";
            await PollAllAsync();
        }

        private async Task ToggleStorageModeAsync()
        {
            if (!_backendOnline || !_gdriveConnected) return;
            string next = _storageMode == "gdrive" ? "local" : "gdrive";
            await HttpRequestAsync("POST", "/api/settings", "{\"storage_mode\":\"" + next + "\"}", 2500, true);
            await PollAllAsync();
        }

        private string[] GetSelectedSongParts()
        {
            if (_lvSongs.SelectedItems.Count == 0) return null;
            string tag = Convert.ToString(_lvSongs.SelectedItems[0].Tag);
            if (string.IsNullOrEmpty(tag)) return null;
            return tag.Split('|');
        }

        private void OpenSafeYouTubeUrl(string url)
        {
            if (string.IsNullOrEmpty(url)) return;
            if (!Regex.IsMatch(url, @"^https://www\.youtube\.com/watch\?v=[A-Za-z0-9_-]{11}$")) return;
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); } catch { }
        }

        private void OpenSelectedActivityLink()
        {
            if (_lvActivity.SelectedItems.Count == 0) return;
            string vid = Convert.ToString(_lvActivity.SelectedItems[0].Tag) ?? "";
            if (!Regex.IsMatch(vid, @"^[A-Za-z0-9_-]{11}$")) return;
            OpenSafeYouTubeUrl("https://www.youtube.com/watch?v=" + vid);
        }

        private void OpenSelectedSongLink()
        {
            var parts = GetSelectedSongParts();
            if (parts == null || parts.Length < 3) return;
            OpenSafeYouTubeUrl(parts[2] ?? "");
        }

        private void CopySelectedSongLink()
        {
            var parts = GetSelectedSongParts();
            if (parts == null || parts.Length < 3) return;
            try { Clipboard.SetText(parts[2]); } catch { }
        }

        private async Task DeleteSelectedSongAsync()
        {
            var parts = GetSelectedSongParts();
            if (parts == null || parts.Length < 2 || !_backendOnline) return;
            await HttpRequestAsync("DELETE", "/api/cache/" + parts[0] + "?mode=" + parts[1], null, 15000, true);
            _lastCacheSig = ""; _lastCatalogVersion = "";
            await PollAllAsync();
        }

        private async Task ClearAllCacheAsync()
        {
            if (!_backendOnline) return;
            var res = MessageBox.Show("確定清空全部快取（包括本地及 Google Drive 伴奏）？", "清空快取", MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
            if (res != DialogResult.Yes) return;
            await HttpRequestAsync("DELETE", "/api/cache", null, 30000, true);
            _lastCacheSig = ""; _lastCatalogVersion = "";
            await PollAllAsync();
        }

        private Task<string> HttpRequestAsync(string method, string path, string jsonBody, int timeoutMs, bool includeAdminToken)
        {
            return Task.Run(() =>
            {
                try
                {
                    var req = (HttpWebRequest)WebRequest.Create(ApiBase + path);
                    req.Method = method;
                    req.Timeout = timeoutMs;
                    req.ReadWriteTimeout = timeoutMs;
                    if (includeAdminToken)
                    {
                        string tok = ReadAdminToken();
                        if (!string.IsNullOrEmpty(tok)) req.Headers["X-Admin-Token"] = tok;
                    }
                    if (jsonBody != null)
                    {
                        byte[] bytes = Encoding.UTF8.GetBytes(jsonBody);
                        req.ContentType = "application/json";
                        req.ContentLength = bytes.Length;
                        using (var s = req.GetRequestStream()) s.Write(bytes, 0, bytes.Length);
                    }
                    using (var resp = (HttpWebResponse)req.GetResponse())
                    using (var sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                    {
                        return sr.ReadToEnd();
                    }
                }
                catch { return null; }
            });
        }

        private static string GetStr(Dictionary<string, object> d, string k, string defVal)
        {
            return d.ContainsKey(k) && d[k] != null ? Convert.ToString(d[k]) : defVal;
        }

        private static int GetInt(Dictionary<string, object> d, string k, int defVal = 0)
        {
            try { return d.ContainsKey(k) && d[k] != null ? Convert.ToInt32(d[k]) : defVal; } catch { return defVal; }
        }

        private static double GetDbl(Dictionary<string, object> d, string k, double defVal = 0)
        {
            try { return d.ContainsKey(k) && d[k] != null ? Convert.ToDouble(d[k]) : defVal; } catch { return defVal; }
        }

        private static bool GetBool(Dictionary<string, object> d, string k, bool defVal = false)
        {
            try { return d.ContainsKey(k) && d[k] != null ? Convert.ToBoolean(d[k]) : defVal; } catch { return defVal; }
        }

        private void MinimizeToTray()
        {
            Hide();
            if (!_trayHintShown)
            {
                _trayHintShown = true;
                _trayIcon.ShowBalloonTip(2200, "YouTube 唱K", "已縮小至系統列（System Tray），點一下圖示即可重新打開。", ToolTipIcon.Info);
            }
        }

        private void RestoreFromTray()
        {
            Show();
            WindowState = FormWindowState.Normal;
            Activate();
            LayoutWorkspace();
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            if (!_isExiting && e.CloseReason == CloseReason.UserClosing)
            {
                e.Cancel = true;
                MinimizeToTray();
                return;
            }
            if (!_isExiting)
            {
                _isExiting = true;
                try { _pollTimer.Stop(); } catch { }
                try { StopBackendCore(); } catch { }
            }
            base.OnFormClosing(e);
        }

        private void OpenInviteManagerDialog()
        {
            if (!_backendOnline)
            {
                MessageBox.Show("請先啟動唱K 服務先可以管理邀請碼。", "提示", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            using (var dlg = new InviteManagerForm(this, _dpiScale, HttpRequestAsync))
            {
                dlg.ShowDialog(this);
            }
        }

        private void QuitApplication()
        {
            _isExiting = true;
            Interlocked.Increment(ref _lifecycleGen);
            try
            {
                try { _cts.Cancel(); } catch { }
                try { _pollTimer.Stop(); } catch { }
                // Close & dispose ContextMenuStrip BEFORE shutdown so no modal tray menu pump can ever keep a zombie process alive!
                try { if (_trayMenu != null) { _trayMenu.Close(); _trayMenu.Dispose(); } } catch { }
                try { StopBackendCore(); } catch { }
                try
                {
                    if (_trayIcon != null)
                    {
                        _trayIcon.Visible = false;
                        _trayIcon.Dispose();
                    }
                }
                catch { }
                if (_iconRunning != null) { try { _iconRunning.Dispose(); } catch { } _iconRunning = null; }
                if (_iconStopped != null) { try { _iconStopped.Dispose(); } catch { } _iconStopped = null; }
                if (_fontModeActive != null) { try { _fontModeActive.Dispose(); } catch { } _fontModeActive = null; }
                if (_fontModeNormal != null) { try { _fontModeNormal.Dispose(); } catch { } _fontModeNormal = null; }
                try { _jobTracker.Dispose(); } catch { }
                try { _showWindowEvent.Dispose(); } catch { }
                try { _showAckEvent.Dispose(); } catch { }
                try { Application.Exit(); } catch { }
            }
            finally
            {
                // Guaranteed OS-level exit so the single-instance Mutex is ALWAYS released immediately (zero zombie lockouts!)
                Environment.Exit(0);
            }
        }
    }

    public sealed class InviteManagerForm : Form
    {
        private readonly float _dpiScale;
        private readonly Func<string, string, string, int, bool, Task<string>> _httpReq;
        private readonly JavaScriptSerializer _json = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };

        private Label _lblStats;
        private TextBox _txtLabel;
        private NumericUpDown _numCount;
        private NumericUpDown _numMaxDevices;
        private Button _btnGenerate;
        private ListView _lvCodes;
        private Button _btnCopySel;
        private Button _btnCopyUnused;
        private Button _btnExport;
        private Button _btnToggle;
        private Button _btnDelete;
        private Button _btnSync;
        private List<Dictionary<string, object>> _latestItems = new List<Dictionary<string, object>>();

        private int S(int px) { return (int)Math.Round(px * _dpiScale); }

        public InviteManagerForm(Form owner, float dpiScale, Func<string, string, string, int, bool, Task<string>> httpReq)
        {
            _dpiScale = dpiScale;
            _httpReq = httpReq;

            AutoScaleMode = AutoScaleMode.None;
            Text = "邀請碼管理";
            Icon = owner.Icon;
            ClientSize = new Size(S(840), S(610));
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterParent;
            BackColor = StudioTheme.BgCanvas;
            ForeColor = StudioTheme.TextPrimary;
            Font = new Font("Microsoft JhengHei UI", 10f);

            BuildUI();
            this.Shown += async (s, e) => await LoadCodesAsync(true);
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            StudioTheme.ApplyDarkTitleBar(this.Handle);
        }

        private Button MakeBtn(string text, int x, int y, int w, int h, Color bg, Color fg)
        {
            var b = new Button
            {
                Text = text,
                Location = new Point(S(x), S(y)),
                Size = new Size(S(w), S(h)),
                BackColor = bg,
                ForeColor = fg,
                FlatStyle = FlatStyle.Flat,
                Cursor = Cursors.Hand,
                Font = new Font("Microsoft JhengHei UI", 9.6f)
            };
            b.FlatAppearance.BorderColor = StudioTheme.BorderSubtle;
            b.FlatAppearance.BorderSize = 1;
            return b;
        }

        private NumericUpDown MakeNum(int x, int y, int w, int min, int max, int val)
        {
            return new NumericUpDown
            {
                Location = new Point(S(x), S(y)),
                Size = new Size(S(w), S(28)),
                Minimum = min,
                Maximum = max,
                Value = val,
                BackColor = StudioTheme.SurfaceBg,
                ForeColor = StudioTheme.TextPrimary,
                Font = new Font("Microsoft JhengHei UI", 10f)
            };
        }

        private void BuildUI()
        {
            int pad = 22;
            int w = 796;

            Controls.Add(new Label
            {
                Text = "邀請碼管理（自動同步 Google Drive ＋ 24/7 NAS）",
                Font = new Font("Microsoft JhengHei UI", 13.5f, FontStyle.Bold),
                ForeColor = StudioTheme.TextPrimary,
                Location = new Point(S(pad), S(14)),
                AutoSize = true
            });

            _lblStats = new Label
            {
                Text = "載入中...",
                Font = new Font("Microsoft JhengHei UI", 9.5f),
                ForeColor = StudioTheme.TextMuted,
                Location = new Point(S(pad), S(44)),
                Size = new Size(S(w), S(22))
            };
            Controls.Add(_lblStats);

            var cardGen = new Panel
            {
                Location = new Point(S(pad), S(74)),
                Size = new Size(S(w), S(84)),
                BackColor = StudioTheme.CardBg
            };
            cardGen.Paint += (s, e) =>
            {
                using (var pen = new Pen(StudioTheme.BorderSubtle, 1))
                    e.Graphics.DrawRectangle(pen, 0, 0, cardGen.Width - 1, cardGen.Height - 1);
            };
            cardGen.Controls.Add(new Label
            {
                Text = "一鍵批量生成邀請碼（個人碼建議 2 部機；群組碼可設 30–100 部機）",
                Font = new Font("Microsoft JhengHei UI", 9.2f),
                ForeColor = StudioTheme.TextMuted,
                Location = new Point(S(14), S(10)),
                AutoSize = true
            });

            cardGen.Controls.Add(new Label { Text = "備註:", ForeColor = StudioTheme.TextMuted, Location = new Point(S(14), S(44)), AutoSize = true });
            _txtLabel = new TextBox
            {
                Text = "",
                Location = new Point(S(60), S(41)),
                Size = new Size(S(165), S(28)),
                BackColor = StudioTheme.SurfaceBg,
                ForeColor = StudioTheme.TextPrimary,
                BorderStyle = BorderStyle.FixedSingle,
                Font = new Font("Microsoft JhengHei UI", 10f)
            };

            cardGen.Controls.Add(new Label { Text = "數量:", ForeColor = StudioTheme.TextMuted, Location = new Point(S(238), S(44)), AutoSize = true });
            _numCount = MakeNum(284, 41, 64, 1, 500, 10);

            cardGen.Controls.Add(new Label { Text = "每碼裝置上限:", ForeColor = StudioTheme.TextMuted, Location = new Point(S(362), S(44)), AutoSize = true });
            _numMaxDevices = MakeNum(474, 41, 64, 1, 500, 2);

            _btnGenerate = MakeBtn("一鍵生成並複製", 556, 37, 224, 36, StudioTheme.AccentWhite, Color.FromArgb(12, 12, 16));
            _btnGenerate.Font = new Font("Microsoft JhengHei UI", 10f, FontStyle.Bold);
            _btnGenerate.Click += async (s, e) => await GenerateCodesAsync();

            cardGen.Controls.AddRange(new Control[] { _txtLabel, _numCount, _numMaxDevices, _btnGenerate });
            Controls.Add(cardGen);

            var listHost = new Panel
            {
                Location = new Point(S(pad), S(170)),
                Size = new Size(S(w), S(368)),
                BackColor = StudioTheme.SurfaceBg,
                Padding = new Padding(1)
            };
            listHost.Paint += (s, e) =>
            {
                using (var pen = new Pen(StudioTheme.BorderSubtle, 1))
                    e.Graphics.DrawRectangle(pen, 0, 0, listHost.Width - 1, listHost.Height - 1);
            };
            _lvCodes = new ListView
            {
                Dock = DockStyle.Fill,
                View = View.Details,
                MultiSelect = true,
                Font = new Font("Consolas", 10f),
                SmallImageList = new ImageList { ImageSize = new Size(1, S(26)) }
            };
            StudioTheme.StyleDarkListView(_lvCodes, new Font("Microsoft JhengHei UI", 8.8f, FontStyle.Bold));
            _lvCodes.Columns.Add("邀請碼", S(172));
            _lvCodes.Columns.Add("備註 / 群組", S(196));
            _lvCodes.Columns.Add("狀態", S(94));
            _lvCodes.Columns.Add("已綁裝置", S(116));
            _lvCodes.Columns.Add("建立時間", S(190));
            _lvCodes.DoubleClick += (s, e) => CopySelectedCodes();
            listHost.Controls.Add(_lvCodes);
            Controls.Add(listHost);

            int ay = 552;
            _btnCopySel = MakeBtn("複製選取碼", pad, ay, 118, 36, StudioTheme.AccentBlue, Color.White);
            _btnCopySel.Font = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Bold);
            _btnCopySel.Click += (s, e) => CopySelectedCodes();

            _btnCopyUnused = MakeBtn("複製全部未使用", pad + 126, ay, 138, 36, StudioTheme.BtnNeutral, StudioTheme.TextPrimary);
            _btnCopyUnused.Click += (s, e) => CopyUnusedCodes();

            _btnExport = MakeBtn("匯出 .txt", pad + 272, ay, 96, 36, StudioTheme.BtnNeutral, StudioTheme.TextPrimary);
            _btnExport.Click += (s, e) => ExportCodesTxt();

            _btnToggle = MakeBtn("停用 / 啟用", pad + 376, ay, 112, 36, StudioTheme.BtnNeutral, StudioTheme.TextPrimary);
            _btnToggle.Click += async (s, e) => await ToggleSelectedAsync();

            _btnDelete = MakeBtn("刪除", pad + 496, ay, 86, 36, StudioTheme.AccentRed, Color.White);
            _btnDelete.Click += async (s, e) => await DeleteSelectedAsync();

            _btnSync = MakeBtn("立即同步 NAS", pad + 590, ay, 206, 36, StudioTheme.AccentGreen, Color.White);
            _btnSync.Font = new Font("Microsoft JhengHei UI", 9.6f, FontStyle.Bold);
            _btnSync.Click += async (s, e) => await SyncNowAsync();

            Controls.AddRange(new Control[] { _btnCopySel, _btnCopyUnused, _btnExport, _btnToggle, _btnDelete, _btnSync });
        }

        private async Task LoadCodesAsync(bool refreshBindings)
        {
            string raw = await _httpReq("GET", "/api/admin/invites?refresh=" + (refreshBindings ? "1" : "0"), null, 20000, true);
            if (IsDisposed) return;
            if (raw == null)
            {
                _lblStats.Text = "讀取失敗，請確認本機後端已更新並重新啟動。";
                return;
            }
            PopulateFromJson(raw);
        }

        private void PopulateFromJson(string raw)
        {
            try
            {
                var doc = _json.Deserialize<Dictionary<string, object>>(raw);
                if (doc == null || !doc.ContainsKey("items")) return;
                int total = doc.ContainsKey("total_codes") ? Convert.ToInt32(doc["total_codes"]) : 0;
                int active = doc.ContainsKey("active_codes") ? Convert.ToInt32(doc["active_codes"]) : 0;
                int bound = doc.ContainsKey("total_bound_devices") ? Convert.ToInt32(doc["total_bound_devices"]) : 0;
                _lblStats.Text = string.Format("總計 {0} 條邀請碼 · 啟用中 {1} 條 · 已綁定 {2} 部裝置（雙擊可複製）", total, active, bound);

                var arr = doc["items"] as ArrayList;
                _latestItems = new List<Dictionary<string, object>>();
                _lvCodes.BeginUpdate();
                _lvCodes.Items.Clear();
                if (arr != null)
                {
                    foreach (var o in arr)
                    {
                        var d = o as Dictionary<string, object>;
                        if (d == null) continue;
                        _latestItems.Add(d);

                        string code = d.ContainsKey("code") ? Convert.ToString(d["code"]) : "";
                        string label = d.ContainsKey("label") && d["label"] != null ? Convert.ToString(d["label"]) : "";
                        bool enabled = !d.ContainsKey("enabled") || Convert.ToBoolean(d["enabled"]);
                        int used = d.ContainsKey("used_devices") ? Convert.ToInt32(d["used_devices"]) : 0;
                        int maxD = d.ContainsKey("max_devices") ? Convert.ToInt32(d["max_devices"]) : 2;
                        double createdTs = d.ContainsKey("created_at") ? Convert.ToDouble(d["created_at"]) : 0;
                        string timeStr = createdTs > 0
                            ? DateTimeOffset.FromUnixTimeSeconds((long)createdTs).ToLocalTime().ToString("yyyy-MM-dd HH:mm")
                            : "-";

                        var lvi = new ListViewItem(code);
                        lvi.SubItems.Add(string.IsNullOrEmpty(label) ? "-" : label);
                        lvi.SubItems.Add(enabled ? "啟用中" : "已停用");
                        lvi.SubItems.Add(string.Format("{0} / {1}", used, maxD));
                        lvi.SubItems.Add(timeStr);
                        lvi.ForeColor = enabled
                            ? (used >= maxD ? StudioTheme.AccentAmberBright : StudioTheme.TextPrimary)
                            : Color.FromArgb(248, 113, 113);
                        lvi.SubItems[2].ForeColor = enabled ? StudioTheme.AccentGreenBright : Color.FromArgb(248, 113, 113);
                        lvi.SubItems[4].ForeColor = StudioTheme.TextMuted;
                        lvi.Tag = code + "|" + (enabled ? "1" : "0");
                        _lvCodes.Items.Add(lvi);
                    }
                }
                _lvCodes.EndUpdate();
            }
            catch { }
        }

        private async Task GenerateCodesAsync()
        {
            _btnGenerate.Enabled = false;
            _btnGenerate.Text = "生成中...";
            try
            {
                string payload = _json.Serialize(new Dictionary<string, object>
                {
                    { "count", (int)_numCount.Value },
                    { "label", (_txtLabel.Text ?? "").Trim() },
                    { "max_devices", (int)_numMaxDevices.Value }
                });
                string resp = await _httpReq("POST", "/api/admin/invites/create", payload, 15000, true);
                if (IsDisposed) return;
                if (resp == null)
                {
                    MessageBox.Show("生成失敗，請確認本機唱K 服務已重啟至最新版本。", "錯誤", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                PopulateFromJson(resp);

                var doc = _json.Deserialize<Dictionary<string, object>>(resp);
                var created = doc != null && doc.ContainsKey("created") ? doc["created"] as ArrayList : null;
                var newCodes = new List<string>();
                if (created != null)
                {
                    foreach (var o in created)
                    {
                        var d = o as Dictionary<string, object>;
                        if (d != null && d.ContainsKey("code")) newCodes.Add(Convert.ToString(d["code"]));
                    }
                }
                if (newCodes.Count > 0)
                {
                    try { Clipboard.SetText(string.Join(Environment.NewLine, newCodes)); } catch { }
                    MessageBox.Show(
                        string.Format("已生成 {0} 條邀請碼，並自動複製到剪貼簿！\n\n正自動同步上 Google Drive 同 NAS，幾秒後即可輸入使用。", newCodes.Count),
                        "生成成功",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Information
                    );
                }
            }
            finally
            {
                if (!IsDisposed)
                {
                    _btnGenerate.Enabled = true;
                    _btnGenerate.Text = "一鍵生成並複製";
                }
            }
        }

        private void CopySelectedCodes()
        {
            if (_lvCodes.SelectedItems.Count == 0) return;
            var list = new List<string>();
            foreach (ListViewItem item in _lvCodes.SelectedItems) list.Add(item.Text);
            try
            {
                Clipboard.SetText(string.Join(Environment.NewLine, list));
                _lblStats.Text = string.Format("已複製 {0} 條邀請碼到剪貼簿 ✓", list.Count);
            }
            catch { }
        }

        private void CopyUnusedCodes()
        {
            var unused = new List<string>();
            foreach (var d in _latestItems)
            {
                bool enabled = !d.ContainsKey("enabled") || Convert.ToBoolean(d["enabled"]);
                int used = d.ContainsKey("used_devices") ? Convert.ToInt32(d["used_devices"]) : 0;
                if (enabled && used == 0 && d.ContainsKey("code")) unused.Add(Convert.ToString(d["code"]));
            }
            if (unused.Count == 0)
            {
                MessageBox.Show("目前無未使用的啟用中邀請碼。", "提示", MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            try
            {
                Clipboard.SetText(string.Join(Environment.NewLine, unused));
                MessageBox.Show(string.Format("已複製全部 {0} 條未使用邀請碼到剪貼簿！", unused.Count), "已複製", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch { }
        }

        private void ExportCodesTxt()
        {
            if (_latestItems.Count == 0) return;
            using (var sfd = new SaveFileDialog
            {
                Title = "匯出邀請碼清單",
                Filter = "Text Files (*.txt)|*.txt",
                FileName = "yt-karaoke-invites-" + DateTime.Now.ToString("yyyyMMdd-HHmm") + ".txt"
            })
            {
                if (sfd.ShowDialog(this) != DialogResult.OK) return;
                var sb = new StringBuilder();
                sb.AppendLine("# YouTube AI 唱K 邀請碼清單 (" + DateTime.Now.ToString("yyyy-MM-dd HH:mm") + ")");
                foreach (var d in _latestItems)
                {
                    string code = d.ContainsKey("code") ? Convert.ToString(d["code"]) : "";
                    string label = d.ContainsKey("label") && d["label"] != null ? Convert.ToString(d["label"]) : "";
                    bool enabled = !d.ContainsKey("enabled") || Convert.ToBoolean(d["enabled"]);
                    int used = d.ContainsKey("used_devices") ? Convert.ToInt32(d["used_devices"]) : 0;
                    int maxD = d.ContainsKey("max_devices") ? Convert.ToInt32(d["max_devices"]) : 2;
                    sb.AppendLine(string.Format("{0}\t{1}\t{2}\t{3}/{4}", code, enabled ? "啟用" : "停用", label, used, maxD));
                }
                File.WriteAllText(sfd.FileName, sb.ToString(), new UTF8Encoding(true));
                MessageBox.Show("已匯出至：\n" + sfd.FileName, "匯出成功", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
        }

        private async Task ToggleSelectedAsync()
        {
            if (_lvCodes.SelectedItems.Count == 0) return;
            foreach (ListViewItem item in _lvCodes.SelectedItems)
            {
                string tag = Convert.ToString(item.Tag) ?? "";
                var parts = tag.Split('|');
                if (parts.Length < 2) continue;
                bool nextEnabled = parts[1] != "1";
                string payload = _json.Serialize(new Dictionary<string, object> { { "code", parts[0] }, { "enabled", nextEnabled } });
                await _httpReq("POST", "/api/admin/invites/toggle", payload, 10000, true);
            }
            await LoadCodesAsync(false);
        }

        private async Task DeleteSelectedAsync()
        {
            if (_lvCodes.SelectedItems.Count == 0) return;
            var ans = MessageBox.Show(
                string.Format("確定永久刪除所選 {0} 條邀請碼？已綁定呢啲碼嘅裝置將會即時失效。", _lvCodes.SelectedItems.Count),
                "刪除邀請碼",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Warning
            );
            if (ans != DialogResult.Yes) return;
            foreach (ListViewItem item in _lvCodes.SelectedItems)
            {
                await _httpReq("DELETE", "/api/admin/invites/" + Uri.EscapeDataString(item.Text), null, 10000, true);
            }
            await LoadCodesAsync(false);
        }

        private async Task SyncNowAsync()
        {
            _btnSync.Enabled = false;
            _btnSync.Text = "同步中...";
            try
            {
                string resp = await _httpReq("POST", "/api/admin/invites/sync", "{}", 30000, true);
                if (IsDisposed) return;
                if (resp != null) PopulateFromJson(resp);
            }
            finally
            {
                if (!IsDisposed)
                {
                    _btnSync.Enabled = true;
                    _btnSync.Text = "立即同步 NAS";
                }
            }
        }
    }
}
