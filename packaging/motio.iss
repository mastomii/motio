; Windows installer for Motio, built with Inno Setup 6 (https://jrsoftware.org/isinfo.php).
; Normally run through packaging\package.ps1, which stages the files and passes the paths:
;   ISCC.exe /DAppVersion=0.1.0 /DStage=..\dist\stage /DOutDir=..\dist packaging\motio.iss

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Stage
  #define Stage "..\dist\stage"
#endif
#ifndef OutDir
  #define OutDir "..\dist"
#endif

[Setup]
; Never change AppId: Windows uses it to recognise upgrades of the same app.
AppId={{EAF2F5DA-9E01-4313-B1DC-7A05C4120106}
AppName=Motio
AppVersion={#AppVersion}
AppVerName=Motio {#AppVersion}
AppPublisher=mastomii
AppPublisherURL=https://github.com/mastomii/motio
AppSupportURL=https://github.com/mastomii/motio/issues
AppUpdatesURL=https://github.com/mastomii/motio/releases
DefaultDirName={autopf}\Motio
DefaultGroupName=Motio
DisableProgramGroupPage=yes
; Per-user by default (no admin prompt); the user may choose an all-users install instead.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=..\LICENSE
SetupIconFile=..\assets\motio.ico
UninstallDisplayIcon={app}\motio.exe
UninstallDisplayName=Motio
OutputDir={#OutDir}
OutputBaseFilename=motio-{#AppVersion}-setup
Compression=lzma2/ultra64
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
CloseApplications=yes
ChangesAssociations=yes

[Tasks]
Name: "openwith"; Description: "Add Motio to ""Open with"" for video files (does not change your default player)"; GroupDescription: "Integration:"
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Shortcuts:"; Flags: unchecked

[Files]
Source: "{#Stage}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Motio"; Filename: "{app}\motio.exe"
Name: "{autodesktop}\Motio"; Filename: "{app}\motio.exe"; Tasks: desktopicon

[Registry]
; A ProgID for "Open with", plus Motio listed under each extension's OpenWithProgids. Nothing here
; takes over an extension's default program; Windows asks the user for that.
Root: HKA; Subkey: "Software\Classes\Motio.Video"; ValueType: string; ValueData: "Video"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Motio.Video\DefaultIcon"; ValueType: string; ValueData: "{app}\motio.exe,0"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Motio.Video\shell\open"; ValueType: string; ValueName: "FriendlyAppName"; ValueData: "Motio"; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Motio.Video\shell\open\command"; ValueType: string; ValueData: """{app}\motio.exe"" ""%1"""; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Applications\motio.exe"; ValueType: string; ValueName: "FriendlyAppName"; ValueData: "Motio"; Flags: uninsdeletekey; Tasks: openwith
Root: HKA; Subkey: "Software\Classes\Applications\motio.exe\shell\open\command"; ValueType: string; ValueData: """{app}\motio.exe"" ""%1"""; Tasks: openwith
#define Ext(E) \
  'Root: HKA; Subkey: "Software\Classes\.' + E + '\OpenWithProgids"; ValueType: string; ValueName: "Motio.Video"; ValueData: ""; Flags: uninsdeletevalue; Tasks: openwith' + NewLine + \
  'Root: HKA; Subkey: "Software\Classes\Applications\motio.exe\SupportedTypes"; ValueType: string; ValueName: ".' + E + '"; ValueData: ""; Tasks: openwith' + NewLine
#emit Ext("mp4") + Ext("mkv") + Ext("avi") + Ext("mov") + Ext("webm") + Ext("m4v") + Ext("ts") + Ext("m2ts") + Ext("mts") + Ext("wmv") + Ext("flv") + Ext("mpg") + Ext("mpeg") + Ext("3gp") + Ext("ogv") + Ext("vob")

[Run]
Filename: "{app}\motio.exe"; Description: "Launch Motio"; Flags: nowait postinstall skipifsilent
