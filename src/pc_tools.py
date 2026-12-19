"""PC access tools for Beru - file system, apps, commands, system info, clipboard, screenshots."""

import asyncio
import logging
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil
import pyautogui
from livekit.agents import RunContext, function_tool

logger = logging.getLogger("agent")

MAX_OUTPUT_CHARS = 4000


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    text = text.strip()
    if len(text) > limit:
        return text[:limit] + "\n... (truncated)"
    return text


# ---------------------------------------------------------------------------
# File System
# ---------------------------------------------------------------------------


@function_tool
async def list_directory(context: RunContext, path: str = "."):
    """List files and folders at a given directory path.

    Args:
        path: The directory path to list, e.g. "C:/Users" or "." for current directory.
    """
    try:
        target = Path(path).expanduser().resolve()
        if not target.exists():
            return f"Path '{path}' does not exist."
        if not target.is_dir():
            return f"'{path}' is not a directory."

        entries = sorted(
            target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
        )
        lines = []
        for entry in entries[:100]:
            if entry.is_dir():
                lines.append(f"  [DIR]  {entry.name}/")
            else:
                size = entry.stat().st_size
                if size < 1024:
                    size_str = f"{size} B"
                elif size < 1024 * 1024:
                    size_str = f"{size / 1024:.1f} KB"
                else:
                    size_str = f"{size / (1024 * 1024):.1f} MB"
                lines.append(f"  [FILE] {entry.name}  ({size_str})")

        header = f"Contents of {target}  ({len(entries)} items"
        if len(entries) > 100:
            header += ", showing first 100"
        header += "):\n"
        return header + "\n".join(lines)
    except PermissionError:
        return f"Permission denied: cannot access '{path}'."
    except Exception as e:
        return f"Error listing directory '{path}': {e}"


@function_tool
async def read_file(context: RunContext, path: str):
    """Read the text contents of a file. Returns the first 5000 characters.

    Args:
        path: The file path to read, e.g. "C:/Users/karth/notes.txt".
    """
    try:
        target = Path(path).expanduser().resolve()
        if not target.exists():
            return f"File '{path}' does not exist."
        if not target.is_file():
            return f"'{path}' is not a file."
        content = target.read_text(encoding="utf-8", errors="replace")
        return _truncate(f"Contents of {target}:\n\n{content}", 5000)
    except PermissionError:
        return f"Permission denied: cannot read '{path}'."
    except Exception as e:
        return f"Error reading file '{path}': {e}"


@function_tool
async def write_file(context: RunContext, path: str, content: str):
    """Write or create a text file with the given content. Overwrites if the file exists.

    Args:
        path: The file path to write to.
        content: The text content to write into the file.
    """
    try:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Successfully wrote {len(content)} characters to {target}."
    except PermissionError:
        return f"Permission denied: cannot write to '{path}'."
    except Exception as e:
        return f"Error writing file '{path}': {e}"


@function_tool
async def delete_file(context: RunContext, path: str):
    """Delete a file. Use with caution — this is permanent.

    Args:
        path: The file path to delete.
    """
    try:
        target = Path(path).expanduser().resolve()
        if not target.exists():
            return f"File '{path}' does not exist."
        if target.is_dir():
            return f"'{path}' is a directory. Use this tool only for files."
        target.unlink()
        return f"Deleted file: {target}"
    except PermissionError:
        return f"Permission denied: cannot delete '{path}'."
    except Exception as e:
        return f"Error deleting file '{path}': {e}"


@function_tool
async def file_info(context: RunContext, path: str):
    """Get metadata about a file or directory: size, modified date, type.

    Args:
        path: The file or directory path.
    """
    try:
        target = Path(path).expanduser().resolve()
        if not target.exists():
            return f"Path '{path}' does not exist."
        stat = target.stat()
        kind = "Directory" if target.is_dir() else "File"
        size = stat.st_size
        modified = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        created = datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M:%S")
        return (
            f"Path: {target}\n"
            f"Type: {kind}\n"
            f"Size: {size:,} bytes ({size / (1024 * 1024):.2f} MB)\n"
            f"Modified: {modified}\n"
            f"Created: {created}\n"
            f"Extension: {target.suffix or 'none'}"
        )
    except Exception as e:
        return f"Error getting info for '{path}': {e}"


# ---------------------------------------------------------------------------
# Applications & Commands
# ---------------------------------------------------------------------------


@function_tool
async def open_application(context: RunContext, name: str):
    """Open a desktop application by name.

    Args:
        name: Application name, e.g. "Notepad", "Chrome", "VS Code", "File Explorer".
    """
    # Common app mappings for Windows
    app_map = {
        "notepad": "notepad.exe",
        "calculator": "calc.exe",
        "paint": "mspaint.exe",
        "file explorer": "explorer.exe",
        "explorer": "explorer.exe",
        "task manager": "taskmgr.exe",
        "cmd": "cmd.exe",
        "command prompt": "cmd.exe",
        "powershell": "powershell.exe",
        "terminal": "wt.exe",
        "windows terminal": "wt.exe",
        "chrome": "chrome.exe",
        "google chrome": "chrome.exe",
        "firefox": "firefox.exe",
        "edge": "msedge.exe",
        "microsoft edge": "msedge.exe",
        "vs code": "code",
        "vscode": "code",
        "visual studio code": "code",
        "spotify": "spotify.exe",
        "discord": "discord.exe",
        "slack": "slack.exe",
        "snipping tool": "snippingtool.exe",
        "settings": "ms-settings:",
        "control panel": "control.exe",
    }

    lookup = name.strip().lower()
    executable = app_map.get(lookup, name)

    try:
        if sys.platform == "win32":
            if executable.startswith("ms-"):
                subprocess.Popen(["start", executable], shell=True)
            else:
                subprocess.Popen(["start", "", executable], shell=True)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-a", executable])
        else:
            subprocess.Popen([executable])
        return f"Opened '{name}' successfully."
    except FileNotFoundError:
        return f"Could not find application '{name}'. It may not be installed or the name might be different."
    except Exception as e:
        return f"Error opening '{name}': {e}"


@function_tool
async def run_command(context: RunContext, command: str):
    """Run a shell command and return its output. Times out after 30 seconds.

    Args:
        command: The shell command to execute, e.g. "dir", "ipconfig", "python --version".
    """
    try:
        result = await asyncio.to_thread(
            subprocess.run,
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(Path.home()),
        )
        output = ""
        if result.stdout:
            output += f"STDOUT:\n{result.stdout}\n"
        if result.stderr:
            output += f"STDERR:\n{result.stderr}\n"
        output += f"Exit code: {result.returncode}"
        return _truncate(output)
    except subprocess.TimeoutExpired:
        return f"Command '{command}' timed out after 30 seconds."
    except Exception as e:
        return f"Error running command '{command}': {e}"


@function_tool
async def list_running_processes(context: RunContext):
    """List the top running processes sorted by memory usage."""
    try:
        procs = []
        for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info"]):
            try:
                info = proc.info
                mem_mb = (
                    info["memory_info"].rss / (1024 * 1024)
                    if info["memory_info"]
                    else 0
                )
                procs.append(
                    {
                        "pid": info["pid"],
                        "name": info["name"],
                        "cpu": info["cpu_percent"] or 0,
                        "mem_mb": mem_mb,
                    }
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        procs.sort(key=lambda p: p["mem_mb"], reverse=True)
        lines = [f"Top processes by memory usage ({len(procs)} total):\n"]
        for p in procs[:25]:
            lines.append(
                f"  PID {p['pid']:>6}  | {p['name']:<30} | CPU: {p['cpu']:>5.1f}% | Mem: {p['mem_mb']:>8.1f} MB"
            )
        return "\n".join(lines)
    except Exception as e:
        return f"Error listing processes: {e}"


@function_tool
async def kill_process(context: RunContext, name_or_pid: str):
    """Kill a running process by its name or PID.

    Args:
        name_or_pid: Process name (e.g. "notepad.exe") or PID number (e.g. "1234").
    """
    try:
        # Try as PID first
        try:
            pid = int(name_or_pid)
            proc = psutil.Process(pid)
            proc_name = proc.name()
            proc.terminate()
            return f"Terminated process '{proc_name}' (PID {pid})."
        except ValueError:
            pass

        # Search by name
        killed = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                if (
                    proc.info["name"]
                    and name_or_pid.lower() in proc.info["name"].lower()
                ):
                    proc.terminate()
                    killed.append(f"{proc.info['name']} (PID {proc.info['pid']})")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if killed:
            return f"Terminated {len(killed)} process(es): {', '.join(killed)}"
        return f"No process found matching '{name_or_pid}'."
    except psutil.AccessDenied:
        return (
            f"Access denied: cannot kill '{name_or_pid}'. Try running as administrator."
        )
    except Exception as e:
        return f"Error killing process '{name_or_pid}': {e}"


# ---------------------------------------------------------------------------
# System Info
# ---------------------------------------------------------------------------


@function_tool
async def get_system_info(context: RunContext):
    """Get system information: OS, CPU, RAM, disk, battery, and uptime."""
    try:
        uname = platform.uname()
        cpu_freq = psutil.cpu_freq()
        mem = psutil.virtual_memory()
        disk = (
            psutil.disk_usage("/")
            if sys.platform != "win32"
            else psutil.disk_usage("C:\\")
        )

        info = [
            f"OS: {uname.system} {uname.release} ({uname.version})",
            f"Machine: {uname.machine}",
            f"Processor: {uname.processor or platform.processor()}",
            f"CPU Cores: {psutil.cpu_count(logical=False)} physical, {psutil.cpu_count()} logical",
            f"CPU Usage: {psutil.cpu_percent(interval=0.5)}%",
        ]

        if cpu_freq:
            info.append(f"CPU Frequency: {cpu_freq.current:.0f} MHz")

        info.extend(
            [
                f"RAM: {mem.used / (1024**3):.1f} GB / {mem.total / (1024**3):.1f} GB ({mem.percent}% used)",
                f"Disk (C:): {disk.used / (1024**3):.1f} GB / {disk.total / (1024**3):.1f} GB ({disk.percent}% used)",
            ]
        )

        try:
            battery = psutil.sensors_battery()
            if battery:
                plug = "plugged in" if battery.power_plugged else "on battery"
                info.append(f"Battery: {battery.percent}% ({plug})")
        except AttributeError:
            pass

        boot_time = datetime.fromtimestamp(psutil.boot_time())
        uptime = datetime.now() - boot_time
        hours, remainder = divmod(int(uptime.total_seconds()), 3600)
        minutes = remainder // 60
        info.append(
            f"Uptime: {hours}h {minutes}m (booted {boot_time.strftime('%Y-%m-%d %H:%M')})"
        )

        return "\n".join(info)
    except Exception as e:
        return f"Error getting system info: {e}"


# ---------------------------------------------------------------------------
# Clipboard
# ---------------------------------------------------------------------------


@function_tool
async def get_clipboard(context: RunContext):
    """Read the current text content from the system clipboard."""
    try:
        import pyperclip

        text = pyperclip.paste()
        if not text:
            return "Clipboard is empty."
        return _truncate(f"Clipboard contents:\n\n{text}", 3000)
    except ImportError:
        # Fallback for Windows
        try:
            result = subprocess.run(
                ["powershell", "-command", "Get-Clipboard"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            text = result.stdout.strip()
            if not text:
                return "Clipboard is empty."
            return _truncate(f"Clipboard contents:\n\n{text}", 3000)
        except Exception as e:
            return f"Error reading clipboard: {e}"
    except Exception as e:
        return f"Error reading clipboard: {e}"


@function_tool
async def set_clipboard(context: RunContext, text: str):
    """Set text content to the system clipboard.

    Args:
        text: The text to copy to the clipboard.
    """
    try:
        import pyperclip

        pyperclip.copy(text)
        return f"Copied {len(text)} characters to clipboard."
    except ImportError:
        # Fallback for Windows
        try:
            process = subprocess.Popen(
                ["powershell", "-command", f"Set-Clipboard -Value '{text}'"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            process.wait(timeout=5)
            return f"Copied {len(text)} characters to clipboard."
        except Exception as e:
            return f"Error setting clipboard: {e}"
    except Exception as e:
        return f"Error setting clipboard: {e}"


# ---------------------------------------------------------------------------
# Desktop Screenshot
# ---------------------------------------------------------------------------


@function_tool
async def take_desktop_screenshot(
    context: RunContext, file_name: str = "desktop_screenshot.png"
):
    """Take a screenshot of the entire desktop screen.

    Args:
        file_name: Optional filename for the screenshot. Defaults to "desktop_screenshot.png".
    """
    try:
        screenshot_dir = Path("screenshots")
        screenshot_dir.mkdir(exist_ok=True)

        if not file_name.endswith(".png"):
            file_name += ".png"

        path = screenshot_dir / file_name
        screenshot = pyautogui.screenshot()
        screenshot.save(str(path))
        width, height = screenshot.size
        return f"Desktop screenshot saved to {path} ({width}x{height} pixels)."
    except Exception as e:
        return f"Error taking desktop screenshot: {e}"


# All tools to register with the main agent
ALL_PC_TOOLS = [
    list_directory,
    read_file,
    write_file,
    delete_file,
    file_info,
    open_application,
    run_command,
    list_running_processes,
    kill_process,
    get_system_info,
    get_clipboard,
    set_clipboard,
    take_desktop_screenshot,
]
