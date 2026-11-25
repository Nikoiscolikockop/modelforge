#pragma once

// MFModernUI.h — ModelForge modern HUD (Slate, UE 5.x)
// A rounded dark panel with a gradient-ish header, action buttons and a
// health bar.  Add to your game module and push it onto the viewport:

//   #include "MFModernUI.h"
//   ...
//   GEngine->GameViewport->AddViewportWidgetContent(SNew(SMFModernHUD));

#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"
#include "Widgets/SNullWidget.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBoxPanel.h"
#include "Widgets/Text/STextBlock.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/SBoxPanel.h"
#include "SlateCore.h"

class SMFModernHUD : public SCompoundWidget
{
public:
    SLATE_BEGIN_ARGS(SMFModernHUD) {}
    SLATE_END_ARGS()

    void Construct(const FArguments& InArgs);
    void SetHealth(float Current, float Max);
    void ShowToast(const FText& Message);

private:
    FReply OnResumeClicked();
    FReply OnSettingsClicked();
    FReply OnMenuClicked();

    TSharedPtr<STextBlock> HealthLabel;
    TSharedPtr<SBorder> HealthFill;
    TSharedPtr<STextBlock> ToastLabel;
    TSharedPtr<SBorder> MenuPanel;
};

