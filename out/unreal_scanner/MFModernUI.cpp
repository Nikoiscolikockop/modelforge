#include "MFModernUI.h"
#include "SlateBasics.h"
#include "Engine/Engine.h"

void SMFModernHUD::Construct(const FArguments& InArgs)
{
    const FLinearColor PanelColor(0.075f, 0.078f, 0.105f, 0.95f);
    const FLinearColor Accent(0.30f, 0.42f, 0.95f);
    const FLinearColor ButtonColor(0.14f, 0.16f, 0.24f, 0.95f);

    auto MakeButton = [this](FText Label, FReply(SMFModernHUD::*Handler)())
    {
        return SNew(SButton)
            .Content()
            [
                SNew(STextBlock)
                .Text(Label)
                .ColorAndOpacity(FSlateColor(FLinearColor::White))
                .Font(FCoreStyle::GetDefaultFontStyle("Bold", 16))
            ]
            .ButtonColorAndOpacity(ButtonColor)
            .OnClicked(this, Handler);
    };

    // health bar fill
    HealthLabel = SNew(STextBlock)
        .Text(FText::FromString(TEXT("HP 100/100")))
        .ColorAndOpacity(FSlateColor(FLinearColor::White));
    TSharedRef<SWidget> HealthRow =
        SNew(SHorizontalBox)
        + SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
        [
            SAssignNew(HealthFill, SBorder)
            .BorderBackgroundColor(FLinearColor(0.25f, 0.85f, 0.42f))
            .Padding(FMargin(80, 6, 0, 6))
            [
                SNew(STextBlock).Text(FText::FromString(TEXT(" ")))
            ]
        ]
        + SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center)
        [
            HealthLabel.ToSharedRef()
        ];

    ChildSlot
    [
        SNew(SVerticalBox)
        // ---- top bar ----------------------------------------------------
        + SVerticalBox::Slot().AutoHeight()
        [
            SNew(SBorder)
            .BorderBackgroundColor(FLinearColor(0.08f, 0.08f, 0.12f, 0.92f))
            .Padding(FMargin(24, 10, 24, 10))
            [
                SNew(SHorizontalBox)
                + SHorizontalBox::Slot().FillWidth(1.0f)
                [
                    SNew(STextBlock)
                    .Text(FText::FromString(TEXT("MODELFORGE GAME")))
                    .Font(FCoreStyle::GetDefaultFontStyle("Bold", 22))
                    .ColorAndOpacity(FSlateColor(FLinearColor::White))
                ]
                + SHorizontalBox::Slot().AutoWidth()
                [
                    SNew(STextBlock)
                    .Text(FText::FromString(TEXT("\u25c6 1,250")))
                    .Font(FCoreStyle::GetDefaultFontStyle("Bold", 20))
                    .ColorAndOpacity(FSlateColor(Accent))
                ]
            ]
        ]
        // ---- spacer ---------------------------------------------------------
        + SVerticalBox::Slot().FillHeight(1.0f)
        [
            SNew(SBorder).BorderBackgroundColor(FLinearColor(0, 0, 0, 0))
            [
                SAssignNew(MenuPanel, SBorder)
                .BorderBackgroundColor(PanelColor)
                .Padding(24.0f)
                .Visibility(EVisibility::Collapsed)
                [
                    SNew(SVerticalBox)
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 0, 0, 18)
                    [
                        SNew(STextBlock)
                        .Text(FText::FromString(TEXT("MENU")))
                        .Font(FCoreStyle::GetDefaultFontStyle("Bold", 24))
                        .ColorAndOpacity(FSlateColor(FLinearColor::White))
                        .Justification(ETextJustify::Center)
                    ]
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 6)
                    [ MakeButton(FText::FromString(TEXT("Resume")), &SMFModernHUD::OnResumeClicked) ]
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 6)
                    [ MakeButton(FText::FromString(TEXT("Settings")), &SMFModernHUD::OnSettingsClicked) ]
                    + SVerticalBox::Slot().AutoHeight().Padding(0, 6)
                    [ MakeButton(FText::FromString(TEXT("Close")), &SMFModernHUD::OnMenuClicked) ]
                ]
            ]
        ]
        // ---- health bar ---------------------------------------------------------
        + SVerticalBox::Slot().AutoHeight().Padding(24, 0, 24, 12)
        [
            SNew(SBorder)
            .BorderBackgroundColor(FLinearColor(0, 0, 0, 0.45f))
            .Padding(6.0f)
            [
                HealthRow
            ]
        ]
        + SVerticalBox::Slot().AutoHeight().Padding(24, 0, 24, 12)
        [
            SNew(STextBlock)
            .Text(FText::FromString(TEXT("M — toggle menu")))
            .ColorAndOpacity(FSlateColor(FLinearColor(0.7f, 0.72f, 0.8f)))
        ]
    ];
}

void SMFModernHUD::SetHealth(float Current, float Max)
{
    float f = FMath::Clamp(Current / FMath::Max(Max, 1.0f), 0.0f, 1.0f);
    if (HealthFill.IsValid())
    {
        HealthFill->SetPadding(FMargin(160.0f * f, 6.0f, 0.0f, 6.0f));
    }
    if (HealthLabel.IsValid())
    {
        HealthLabel->SetText(FText::FromString(
            FString::Printf(TEXT("HP %d/%d"), (int32)Current, (int32)Max)));
    }
}

void SMFModernHUD::ShowToast(const FText& Message)
{
    if (ToastLabel.IsValid()) { ToastLabel->SetText(Message); }
}

FReply SMFModernHUD::OnResumeClicked()
{
    if (MenuPanel.IsValid())
        MenuPanel->SetVisibility(EVisibility::Collapsed);
    return FReply::Handled();
}

FReply SMFModernHUD::OnSettingsClicked()
{
    return FReply::Handled();
}

FReply SMFModernHUD::OnMenuClicked()
{
    if (MenuPanel.IsValid())
        MenuPanel->SetVisibility(MenuPanel->GetVisibility().IsVisible()
            ? EVisibility::Collapsed : EVisibility::Visible);
    return FReply::Handled();
}
