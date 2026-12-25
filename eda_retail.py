# ============================================================
# مشروع علم البيانات: تحليل مبيعات متجر إلكتروني
# 541,909 عملية بيع ومرتجع من متجر هدايا بريطاني (ديسمبر 2010 - ديسمبر 2011)
# المراحل: فهم البيانات، فحص الجودة، التنظيف، التحليل، الرسوم، النتائج
# الأدوات: Pandas و NumPy و Matplotlib بس
# ============================================================

import os

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ألوان الرسوم: كحلي ودهبي
NAVY = "#0b2c5f"
GOLD = "#c9a227"

# ============================================================
# تحميل البيانات: لو الملف موجود جنب الكود بنقراه
# ولو مش موجود بننزله من الرابط
# رقم الفاتورة وكود المنتج بنقرأهم كنص لأن فيهم حروف
# (رقم فاتورة الإلغاء بيبدأ بحرف C، وفي أكواد خدمات زي POST)
# ============================================================
FILE_NAME = "online_retail.csv"
URL = "https://raw.githubusercontent.com/dbdmg/data-science-lab/master/datasets/online_retail.csv"

if os.path.exists(FILE_NAME):
    df = pd.read_csv(FILE_NAME, dtype={"InvoiceNo": str, "StockCode": str})
else:
    df = pd.read_csv(URL, dtype={"InvoiceNo": str, "StockCode": str})
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns")

# ============================================================
# المرحلة 1: فهم البيانات
# بنبص على الشكل العام والأعمدة والإحصائيات الأساسية
# ============================================================
print("\n===== Stage 1: Data Understanding =====")
print("Shape:", df.shape)
print("\nFirst 3 rows:")
print(df.head(3))
print("\nLast 3 rows:")
print(df.tail(3))
print("\nData types:")
print(df.dtypes)

NUM_COLS = ["Quantity", "UnitPrice"]
print("\nDescriptive statistics of numeric columns:")
print(df[NUM_COLS].describe().round(2))

dates = pd.to_datetime(df["InvoiceDate"], format="mixed")
print(f"\nDate range: {dates.min()} to {dates.max()}")
print(f"Number of invoices: {df['InvoiceNo'].nunique()}")
print(f"Number of products (StockCode): {df['StockCode'].nunique()}")
print(f"Number of known customers: {df['CustomerID'].nunique()}")
print(f"Number of countries: {df['Country'].nunique()}")
print("\nTop 5 countries by number of rows:")
print(df["Country"].value_counts().head(5))

# ============================================================
# المرحلة 2: فحص جودة البيانات
# البيانات دي حقيقية وخامة، ففيها مشاكل كتير لازم نوثقها
# ============================================================
print("\n===== Stage 2: Data Quality Assessment =====")

# النواقص: عملاء كتير مش مسجلين، ووصف منتجات ناقص
missing = df.isna().sum()
print("Missing values per column:")
print(missing[missing > 0])
print(f"Total missing values: {missing.sum()}")
print(f"Rows with unknown customer: {df['CustomerID'].isna().sum()} "
      f"({100 * df['CustomerID'].isna().mean():.1f}% of all rows)")

# التكرار: نفس الصف كله متسجل مرتين
print(f"\nDuplicated rows: {df.duplicated().sum()}")

# الإلغاءات والمرتجعات: فاتورة الإلغاء بتبدأ بحرف C
# وفي صفوف كميتها بالسالب (مرتجع أو تسوية مخزن)
cancel_rows = df["InvoiceNo"].str.startswith("C").sum()
neg_qty = (df["Quantity"] < 0).sum()
print(f"\nCancellation rows (InvoiceNo starts with C): {cancel_rows}")
print(f"Rows with negative quantity: {neg_qty}")

# أسعار صفر أو سالبة: مش بيع حقيقي
zero_price = (df["UnitPrice"] == 0).sum()
neg_price = (df["UnitPrice"] < 0).sum()
print(f"\nRows with zero unit price: {zero_price}")
print(f"Rows with negative unit price: {neg_price}")

# كل الصفوف اللي وصفها ناقص سعرها صفر أصلاً (صفوف تالفة)
print(f"Missing-description rows that also have zero price: "
      f"{((df['Description'].isna()) & (df['UnitPrice'] == 0)).sum()} "
      f"out of {df['Description'].isna().sum()}")

# أكواد مش منتجات: رسوم شحن وخدمات (كودها بيبدأ بحرف مش رقم)
fee_rows = ~df["StockCode"].str[0].str.isdigit()
print(f"\nRows with service/fee codes (not products): {fee_rows.sum()}")
print("Top fee codes:")
print(df.loc[fee_rows, "StockCode"].value_counts().head(5))

# قيم متطرفة: أكبر وأصغر كمية وسعر
print(f"\nQuantity range: {df['Quantity'].min()} to {df['Quantity'].max()}")
print(f"Unit price range: {df['UnitPrice'].min()} to {df['UnitPrice'].max()}")

# أكبر 3 صفوف من حيث قيمة الصف (الكمية × السعر)
line_value = (df["Quantity"] * df["UnitPrice"]).abs()
top_idx = line_value.sort_values(ascending=False).head(3).index
print("\nBiggest 3 rows by line value:")
print(df.loc[top_idx, ["InvoiceNo", "StockCode", "Description",
                       "Quantity", "UnitPrice"]].to_string(index=False))

# ============================================================
# المرحلة 3: تنظيف البيانات وتجهيزها
# كل قرار هنا له سبب، والأصل زي ما هو في ملفه
# ============================================================
print("\n===== Stage 3: Data Cleaning and Preparation =====")

# 1) بنشيل الصفوف المتكررة بالكامل: نفس العملية اتسجلت مرتين
#    ولو سبناها هنحسب البيع مرتين
df = df.drop_duplicates()
print(f"Shape after dropping duplicates: {df.shape}")

# 2) بنشيل الصفوف اللي سعرها صفر أو سالب: مش بيع حقيقي
#    (هدايا تالفة أو أخطاء إدخال) ومفيهاش أي معلومة عن الإيراد
#    والقرار ده بيخلصنا كمان من كل الصفوف اللي وصفها ناقص
df = df[df["UnitPrice"] > 0]
print(f"Shape after dropping rows with price <= 0: {df.shape}")
print(f"Missing descriptions left: {df['Description'].isna().sum()}")

# 3) العميل المجهول: مش هنقدر نخترع له رقم، فبنحط 0 بمعنى
#    "عميل غير مسجل" وبنخلي الصفوف لأن بيعها حقيقي وله إيراد
unknown_customers = df["CustomerID"].isna().sum()
df["CustomerID"] = df["CustomerID"].fillna(0).astype(int)
print(f"Rows kept with unknown customer (CustomerID = 0): {unknown_customers}")

# 4) التاريخ كان نص، بنحوله لتاريخ حقيقي ونطلع منه أجزاء مفيدة
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="mixed",
                                   errors="coerce")
print(f"Dates that failed to parse: {df['InvoiceDate'].isna().sum()}")
df["Year"] = df["InvoiceDate"].dt.year
df["Month"] = df["InvoiceDate"].dt.month
df["YearMonth"] = df["InvoiceDate"].dt.strftime("%Y-%m")
df["Hour"] = df["InvoiceDate"].dt.hour

# 5) قيمة كل صف = الكمية × سعر الوحدة
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

# 6) علامة المرتجع: فاتورة إلغاء (بتبدأ بـ C) أو كمية سالبة
#    بنخلي المرتجعات في البيانات ومعلمين عليها، لأنها فلوس
#    رجعت فعلاً ولو شيلناها الإيراد الصافي هيبقى شكله أكبر من الحقيقة
df["IsReturn"] = df["InvoiceNo"].str.startswith("C") | (df["Quantity"] < 0)
print(f"Return/cancellation rows kept and flagged: {df['IsReturn'].sum()}")

print(f"\nFinal cleaned shape: {df.shape}")
print(f"Total missing values in cleaned data: {df.isna().sum().sum()}")
print(f"Duplicated rows in cleaned data: {df.duplicated().sum()}")
df.to_csv("retail_cleaned.csv", index=False)
print("Saved: retail_cleaned.csv")

# ============================================================
# المرحلتين 4 و 5: التحليل والرسوم البيانية
# كل رسمة تحتها تفسير سطر واحد، وبتتحفظ كصورة
# المبيعات = الصفوف اللي مش مرتجع، والإيراد الصافي = الكل
# ============================================================
print("\n===== Stages 4+5: EDA and Visualization =====")
sales = df[~df["IsReturn"]]

# --- رسمة 1: الإيراد الصافي كل شهر ---
monthly_revenue = df.groupby("YearMonth")["TotalPrice"].sum()
plt.figure(figsize=(9, 4.5))
bars = plt.bar(monthly_revenue.index, monthly_revenue.values,
               color=NAVY, edgecolor=GOLD, linewidth=1.0)
plt.bar_label(bars, fmt="%.0f", fontsize=7.5, rotation=90)
plt.title("Net Revenue by Month")
plt.ylabel("Net Revenue (GBP)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("rchart1_monthly_revenue.png", dpi=130)
plt.show()
plt.close()
print("Chart 1 saved: rchart1_monthly_revenue.png")
print(f"تفسير: أعلى شهر في الإيراد الصافي هو {monthly_revenue.idxmax()} "
      f"بإيراد {monthly_revenue.max():,.0f} جنيه، والمبيعات بتزيد "
      "كل ما نقرب من آخر السنة (موسم الكريسماس).")

# --- رسمة 2: أعلى 10 منتجات في الإيراد ---
# بنستبعد أكواد الرسوم والخدمات لأنها مش منتجات
FEE_CODES = ["POST", "DOT", "M", "D", "C2", "BANK CHARGES",
             "AMAZONFEE", "CRUK", "S", "B", "m"]
products = sales[~sales["StockCode"].isin(FEE_CODES)]
top_products = (products.groupby("Description")["TotalPrice"].sum()
                .sort_values(ascending=False).head(10).iloc[::-1])
plt.figure(figsize=(9, 5))
bars = plt.barh([str(name)[:40] for name in top_products.index],
                top_products.values, color=NAVY, edgecolor=GOLD, linewidth=1.0)
plt.bar_label(bars, fmt="%.0f")
plt.title("Top 10 Products by Revenue (sales only)")
plt.xlabel("Revenue (GBP)")
plt.tight_layout()
plt.savefig("rchart2_top_products.png", dpi=130)
plt.show()
plt.close()
print("Chart 2 saved: rchart2_top_products.png")
print(f"تفسير: أعلى منتج في الإيراد هو «{top_products.index[-1]}» "
      f"بإيراد {top_products.iloc[-1]:,.0f} جنيه.")

# --- رسمة 3: أعلى 8 دول في الإيراد الصافي ---
country_revenue = (df.groupby("Country")["TotalPrice"].sum()
                   .sort_values(ascending=False).head(8))
plt.figure(figsize=(8, 4.5))
bars = plt.bar(country_revenue.index, country_revenue.values,
               color=NAVY, edgecolor=GOLD, linewidth=1.2)
plt.bar_label(bars, fmt="%.0f", fontsize=8)
plt.title("Net Revenue by Country (Top 8)")
plt.ylabel("Net Revenue (GBP)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("rchart3_top_countries.png", dpi=130)
plt.show()
plt.close()
uk_share = 100 * df.loc[df["Country"] == "United Kingdom",
                        "TotalPrice"].sum() / df["TotalPrice"].sum()
print("Chart 3 saved: rchart3_top_countries.png")
print(f"تفسير: بريطانيا لوحدها {uk_share:.1f}% من الإيراد الصافي، "
      f"وباقي الدول الـ{df['Country'].nunique() - 1} كلها مع بعض "
      f"{100 - uk_share:.1f}% بس.")

# --- رسمة 4: المبيعات مقابل المرتجعات والإلغاءات ---
type_counts = pd.Series({
    "Sales": int((~df["IsReturn"]).sum()),
    "Returns/Cancellations": int(df["IsReturn"].sum()),
})
plt.figure(figsize=(7, 4.5))
bars = plt.bar(type_counts.index, type_counts.values,
               color=NAVY, edgecolor=GOLD, linewidth=1.2)
plt.bar_label(bars)
plt.title("Sales Rows vs Returns/Cancellations Rows")
plt.ylabel("Number of Rows")
plt.tight_layout()
plt.savefig("rchart4_sales_vs_returns.png", dpi=130)
plt.show()
plt.close()
returns_value = df.loc[df["IsReturn"], "TotalPrice"].sum()
print("Chart 4 saved: rchart4_sales_vs_returns.png")
print(f"تفسير: المرتجعات والإلغاءات {100 * df['IsReturn'].mean():.1f}% "
      f"من الصفوف، وقيمتها {abs(returns_value):,.0f} جنيه رجعوا للعملاء.")

# --- رسمة 5: توزيع الكمية في صفوف البيع ---
qty_clip = sales.loc[sales["Quantity"] <= 100, "Quantity"]
plt.figure(figsize=(7, 4.5))
plt.hist(qty_clip, bins=20, color=NAVY, edgecolor=GOLD, linewidth=0.8)
plt.title("Distribution of Quantity per Row (sales, up to 100)")
plt.xlabel("Quantity")
plt.ylabel("Number of Rows")
plt.tight_layout()
plt.savefig("rchart5_quantity_hist.png", dpi=130)
plt.show()
plt.close()
print("Chart 5 saved: rchart5_quantity_hist.png")
print(f"تفسير: معظم صفوف البيع كميتها صغيرة (الوسيط "
      f"{sales['Quantity'].median():.0f} بس)، و"
      f"{100 * len(qty_clip) / len(sales):.1f}% من الصفوف كميتها 100 أو أقل، "
      "والباقي طلبات جملة كبيرة.")

# --- رسمة 6: توزيع سعر الوحدة في صفوف البيع ---
price_clip = sales.loc[sales["UnitPrice"] <= 20, "UnitPrice"]
plt.figure(figsize=(7, 4.5))
plt.hist(price_clip, bins=20, color=NAVY, edgecolor=GOLD, linewidth=0.8)
plt.title("Distribution of Unit Price (sales, up to 20 GBP)")
plt.xlabel("Unit Price (GBP)")
plt.ylabel("Number of Rows")
plt.tight_layout()
plt.savefig("rchart6_unitprice_hist.png", dpi=130)
plt.show()
plt.close()
print("Chart 6 saved: rchart6_unitprice_hist.png")
print(f"تفسير: أغلب المنتجات رخيصة (الوسيط {sales['UnitPrice'].median():.2f} "
      f"جنيه)، و{100 * len(price_clip) / len(sales):.1f}% من صفوف البيع "
      "سعر وحدتها 20 جنيه أو أقل — ده متجر هدايا بأسعار صغيرة.")

# --- رسمة 7: خريطة العلاقات بين الأعمدة الرقمية ---
heat_cols = ["Quantity", "UnitPrice", "TotalPrice", "Hour", "Month"]
corr_matrix = df[heat_cols].corr()
cmap = LinearSegmentedColormap.from_list("navy_gold", [NAVY, "#ffffff", GOLD])
plt.figure(figsize=(8, 6.5))
plt.imshow(corr_matrix, cmap=cmap, vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(heat_cols)), heat_cols, rotation=45, ha="left")
plt.yticks(range(len(heat_cols)), heat_cols)
for i in range(len(heat_cols)):
    for j in range(len(heat_cols)):
        plt.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}",
                 ha="center", va="center", fontsize=9)
plt.title("Correlation Heatmap of Numeric Columns")
plt.tight_layout()
plt.savefig("rchart7_correlation_heatmap.png", dpi=130)
plt.show()
plt.close()
print("Chart 7 saved: rchart7_correlation_heatmap.png")
corr_qty = np.corrcoef(df["Quantity"], df["TotalPrice"])[0, 1]
corr_price = np.corrcoef(df["UnitPrice"], df["TotalPrice"])[0, 1]
print(f"تفسير: العلاقة بين الكمية وقيمة الصف قوية وموجبة ({corr_qty:.2f})، "
      f"وبين السعر وقيمة الصف ضعيفة وسالبة ({corr_price:.2f}) لأن "
      "المنتجات الغالية بتتباع بكميات صغيرة والرخيصة بتتباع بالجملة، "
      "والساعة والشهر ملهمش علاقة تقريباً بقيمة الصف.")

# ============================================================
# المرحلة 6: أهم النتائج
# أرقام نهائية محسوبة من البيانات نفسها
# ============================================================
print("\n===== Stage 6: Insights and Findings =====")

net_revenue = df["TotalPrice"].sum()
gross_sales = sales["TotalPrice"].sum()
n_sales_invoices = sales["InvoiceNo"].nunique()
avg_invoice = sales.groupby("InvoiceNo")["TotalPrice"].sum().mean()
top_product_qty = (products.groupby("Description")["Quantity"].sum()
                   .sort_values(ascending=False))
cancel_invoices = df.loc[df["InvoiceNo"].str.startswith("C"),
                         "InvoiceNo"].nunique()
unknown_rev_share = (100 * sales.loc[sales["CustomerID"] == 0,
                                     "TotalPrice"].sum() / gross_sales)
peak_hour = sales["Hour"].value_counts().idxmax()

print(f"1) Net revenue for the whole year: {net_revenue:,.2f} GBP "
      f"(gross sales {gross_sales:,.2f} minus returns "
      f"{abs(returns_value):,.2f}).")
print(f"2) Sales invoices: {n_sales_invoices} with an average invoice "
      f"value of {avg_invoice:,.2f} GBP.")
print(f"3) The United Kingdom alone is {uk_share:.1f}% of net revenue "
      f"out of {df['Country'].nunique()} countries.")
print(f"4) Best month: {monthly_revenue.idxmax()} with "
      f"{monthly_revenue.max():,.2f} GBP net revenue. December 2011 "
      "has only 9 days in the data, so it looks small.")
print(f"5) Top product by revenue: {top_products.index[-1]} "
      f"({top_products.iloc[-1]:,.2f} GBP). Top product by quantity: "
      f"{top_product_qty.index[0]} ({top_product_qty.iloc[0]:,} items).")
print(f"6) Returns/cancellations: {df['IsReturn'].sum()} rows "
      f"({100 * df['IsReturn'].mean():.1f}% of cleaned rows) in "
      f"{cancel_invoices} cancellation invoices.")
print(f"7) Unknown (guest) customers are "
      f"{100 * (df['CustomerID'] == 0).mean():.1f}% of cleaned rows and "
      f"{unknown_rev_share:.1f}% of sales revenue - we cannot analyse "
      "who they are.")
print(f"8) Correlation quantity vs line value: {corr_qty:.2f}, "
      f"unit price vs line value: {corr_price:.2f}.")
print(f"9) Peak ordering hour: {peak_hour}:00 - most order lines "
      "are placed around midday.")

print("\nDone. All charts and the cleaned file are saved.")
