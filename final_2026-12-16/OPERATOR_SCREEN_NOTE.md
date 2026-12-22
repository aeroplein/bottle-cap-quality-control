# Operator screen reference

This note applies to the delivery folder built from the Turkish EXE's embedded panel. Controls are mainly in English and the completed decision card is in Turkish.

| On-screen text | Meaning |
|---|---|
| SON TAMAMLANAN KARAR | Last completed model decision |
| Sağlam | The model classified the cap as intact |
| Kusurlu | The model classified the cap as defective |
| Tahmini kusur türü | Predicted defect type |
| Yüzey çukuru | Surface pit or dent (AK) |
| Çizik | Scratch (HS) |
| Yüzey kirlenmesi | Surface contamination (ZW) |
| Belirleniyor… | Defect type classification is pending |
| Tür belirsiz | Defect type is unknown |
| Tür belirlenemedi | Defect type is unavailable |

Use **Decision frame** to inspect the image associated with the decision. In the ResNet18 view, the expander may also show **ResNet18 input region**.

The history indicators are **Attempts**, **Accepted**, **Rejected** and **Timeouts**. In Experiment mode, the ground-truth and physical outcome choices still use **Intact** and **Defective**.

The previous completed decision can remain visible while the next cap is being inspected or after a timeout. Check the current station status and recent history when interpreting it.

When displayed, **Arduino D10 hedefi** is the target angle reported by the Arduino. It does not measure the actual servo shaft position.
