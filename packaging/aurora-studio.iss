; Aurora Studio Windows Standard Installer (Inno Setup 6)
; Build with: iscc /DAppVersion="0.1.0" /DStageDir="..\..\05_deliverables\aurora-studio-20261129-v3-win-full" aurora-studio.iss

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

#ifndef StageDir
  #define StageDir "..\target\release"
#endif

[Setup]
AppId={{8D6D4A9E-4B1C-4F5F-A5E2-91F0B3A7C101}
AppName=Aurora Studio
AppVersion={#AppVersion}
AppPublisher=Aurora Studio
DefaultDirName={autopf}\Aurora Studio
DefaultGroupName=Aurora Studio
AllowNoIcons=yes
Compression=lzma2/normal
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
OutputBaseFilename=Aurora-Studio-{#AppVersion}-win64-Setup
UninstallDisplayIcon={app}\aurora-studio.exe
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Dirs]
; Standard install-adjacent presets directory (shared/bundled)
Name: "{app}\presets"
; Standard per-user presets directory (%APPDATA%\Aurora Studio\presets); kept on uninstall
Name: "{userappdata}\Aurora Studio\presets"; Flags: uninsneveruninstall

[Files]
Source: "{#StageDir}\aurora-studio.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\aurora_device_check.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StageDir}\jxl*.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "{#StageDir}\libraw\*"; DestDir: "{app}\libraw"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "{#StageDir}\models\*"; DestDir: "{app}\models"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "{#StageDir}\assets\*"; DestDir: "{app}\assets"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "{#StageDir}\presets\*"; DestDir: "{app}\presets"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist

[Icons]
Name: "{group}\Aurora Studio"; Filename: "{app}\aurora-studio.exe"
Name: "{group}\Aurora Studio Presets Folder"; Filename: "{userappdata}\Aurora Studio\presets"
Name: "{autodesktop}\Aurora Studio"; Filename: "{app}\aurora-studio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\aurora-studio.exe"; Description: "{cm:LaunchProgram,Aurora Studio}"; Flags: nowait postinstall skipifsilent
