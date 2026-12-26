using System;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using System.Windows.Forms;
using System.Diagnostics;
using System.Reflection;
using System.Drawing;

[assembly: AssemblyTitle("Cap Inspection")]
[assembly: AssemblyProduct("Cap Inspection")]
[assembly: AssemblyVersion("1.0.0.0")]

class CapInspection {
    const string Title = "Cap Inspection";
    static string root = @"C:\Projeler\interdisciplinary";
    static string url;
    static Process worker;
    static bool Healthy() {
        try {
            var request = (HttpWebRequest)WebRequest.Create(url + "/_stcore/health");
            request.Timeout = 700;
            request.Proxy = null;
            using (var response = request.GetResponse())
            using (var reader = new StreamReader(response.GetResponseStream()))
                return reader.ReadToEnd().Trim() == "ok";
        } catch (WebException) { return false; }
    }
    static void Open() {
        Process.Start(new ProcessStartInfo(url) {UseShellExecute=true});
    }
    static void Launch(bool check, EventWaitHandle reopen) {
        var exe = Path.Combine(root, @".venv_gpu\Scripts\python.exe");
        foreach (string name in new [] {exe, "panel_server.py", "inspection.py", "config.json", @"outputs\station_resnet_v1.npz"}) {
            if (!File.Exists(Path.Combine(root,name)))
                throw new FileNotFoundException("Required project file missing: " + name);
        }
        var dir = Path.Combine(root, @"outputs\desktop",Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var assembly = Assembly.GetExecutingAssembly();
        foreach (string name in assembly.GetManifestResourceNames()) {
            using (var input=assembly.GetManifestResourceStream(name))
            using (var output=File.Create(Path.Combine(dir,name))) input.CopyTo(output);
        }
        try {
            var socket = new TcpListener(IPAddress.Loopback,0);
            socket.Start();
            int port = ((IPEndPoint)socket.LocalEndpoint).Port;
            socket.Stop();
            url = "http://127.0.0.1:" + port;
            var proc = new ProcessStartInfo(exe,
                "-X utf8 panel_server.py run \"" + Path.Combine(dir,"operator_panel.py") +
                "\" --server.address 127.0.0.1 --server.port " + port +
                " --server.headless true --browser.gatherUsageStats false --server.fileWatcherType none --runner.postScriptGC false --theme.base light --theme.primaryColor #066b63");
            proc.WorkingDirectory=root;
            proc.UseShellExecute=false;
            proc.CreateNoWindow=true;
            proc.EnvironmentVariables["PYTHONPATH"]=dir + ";" + root;
            proc.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"]="1";
            worker=Process.Start(proc);
            var timer=Stopwatch.StartNew();
            while(!Healthy()) {
                if (worker.HasExited || timer.Elapsed.TotalSeconds>40)
                    throw new Exception("The inspection server could not start. Check the Python environment in " + root);
                Thread.Sleep(200);
            }
            if(check) return;
            using(var tray=new NotifyIcon())
            using(var menu=new ContextMenuStrip())
            using(var tick=new System.Windows.Forms.Timer()) {
                tray.Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
                tray.Text=Title;
                menu.Items.Add("Open panel",null,delegate {Open();});
                menu.Items.Add("Exit",null,delegate {
                    if(MessageBox.Show("Disconnect the camera and Arduino in the panel before exiting. Stop the local server now?",Title,MessageBoxButtons.YesNo,MessageBoxIcon.Question)==DialogResult.Yes)
                        Application.ExitThread();
                });
                tray.ContextMenuStrip=menu;
                tray.DoubleClick+=delegate {Open();};
                tray.Visible=true;
                tick.Interval=500;
                tick.Tick+=delegate {
                    if(worker.HasExited) Application.ExitThread();
                    else if(reopen.WaitOne(0)) Open();
                };
                tick.Start();
                Open();
                tray.ShowBalloonTip(3000,Title,"Use this icon to reopen the panel or exit.",ToolTipIcon.Info);
                Application.Run();
                tray.Visible=false;
            }
        } finally {
            if(worker!=null && !worker.HasExited) {worker.Kill();worker.WaitForExit(5000);}
            foreach(string name in assembly.GetManifestResourceNames()) File.Delete(Path.Combine(dir,name));
            if(Directory.GetFileSystemEntries(dir).Length==0) Directory.Delete(dir);
        }
    }
    [STAThread]
    static int Main(string[] args) {
        bool check=Array.IndexOf(args,"--self-test")>=0;
        try {
            bool created;
            using (var reopen=new EventWaitHandle(false,EventResetMode.AutoReset,@"Local\CapInspection_Ramp_01"+(check?"_test":""),out created)) {
                if(!created) {reopen.Set();return 0;}
                Launch(check,reopen);
            }
            return 0;
        } catch(Exception e) {
            if(check) File.WriteAllText(Path.Combine(root,"outputs","desktop_error.log"),e.ToString());
            else MessageBox.Show(e.Message,Title,MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
