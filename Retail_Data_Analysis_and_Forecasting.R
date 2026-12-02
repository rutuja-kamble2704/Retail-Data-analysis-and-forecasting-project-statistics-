# Analysis and Multiple Linear Regression
############################################################

install.packages("caret")
install.packages("psych")

# Loading Libraries
library(readr)
library(dplyr)
library(ggplot2)
library(lubridate)
library(caret)
library(car)
library(psych)

# Loading Dataset

retail_transactions <- read_csv("E:/retail_transactions.csv")

View(retail_transactions)

# Preparing Dataset

retail_transactions$Date <- as.Date(retail_transactions$Date, format = "%d-%m-%Y")

retail_transactions$Region <- as.factor(retail_transactions$Region)
retail_transactions$Store_ID <- as.factor(retail_transactions$Store_ID)
retail_transactions$Product_Category <- as.factor(retail_transactions$Product_Category)
retail_transactions$Customer_Type <- as.factor(retail_transactions$Customer_Type)
retail_transactions$Payment_Method <- as.factor(retail_transactions$Payment_Method)
retail_transactions$Sales_Channel <- as.factor(retail_transactions$Sales_Channel)

retail_transactions <- na.omit(retail_transactions)

# Exploring Dataset

dim(retail_transactions)

str(retail_transactions)

summary(retail_transactions)

colSums(is.na(retail_transactions))

# Simple Random Sampling

set.seed(25221451)

simple_random_sample <- retail_transactions %>%
  slice_sample(prop = 0.20)

nrow(simple_random_sample)

summary(simple_random_sample)

describe(simple_random_sample$Sales_Revenue)

# Systematic Sampling

N <- nrow(retail_transactions)

sample_size <- ceiling(N * 0.20)

sampling_interval <- floor(N / sample_size)

set.seed(25221451)

starting_point <- sample(1:sampling_interval, 1)

systematic_sample <- retail_transactions[
  seq(starting_point, N, by = sampling_interval),
]

systematic_sample <- head(systematic_sample, sample_size)

nrow(systematic_sample)

summary(systematic_sample)

describe(systematic_sample$Sales_Revenue)

# Comparing Sampling Methods

sampling_comparison <- data.frame(
  Sampling_Method = c("Population", "Simple Random", "Systematic"),
  Sample_Size = c(
    nrow(retail_transactions),
    nrow(simple_random_sample),
    nrow(systematic_sample)
  ),
  Mean_Sales = c(
    mean(retail_transactions$Sales_Revenue),
    mean(simple_random_sample$Sales_Revenue),
    mean(systematic_sample$Sales_Revenue)
  ),
  SD_Sales = c(
    sd(retail_transactions$Sales_Revenue),
    sd(simple_random_sample$Sales_Revenue),
    sd(systematic_sample$Sales_Revenue)
  )
)

print(sampling_comparison)

# Descriptive Statistical Analysis

describe(retail_transactions$Sales_Revenue)

describe(retail_transactions$Profit)

describe(retail_transactions$Advertising_Spend)

describe(retail_transactions$Units_Sold)

# Analysing Sales Revenue Distribution

ggplot(retail_transactions, aes(x = Sales_Revenue)) +
  geom_histogram(bins = 30, fill = "steelblue", color = "black") +
  labs(
    title = "Distribution of Sales Revenue",
    x = "Sales Revenue",
    y = "Frequency"
  ) +
  theme_minimal()

ggplot(retail_transactions, aes(y = Sales_Revenue)) +
  geom_boxplot(fill = "lightblue") +
  labs(
    title = "Boxplot of Sales Revenue",
    y = "Sales Revenue"
  ) +
  theme_minimal()

# Analysing Sales Revenue by Region

region_sales <- retail_transactions %>%
  group_by(Region) %>%
  summarise(
    Total_Sales = sum(Sales_Revenue),
    Average_Sales = mean(Sales_Revenue),
    SD_Sales = sd(Sales_Revenue),
    Transaction_Count = n()
  )

print(region_sales)

ggplot(retail_transactions, aes(x = Region, y = Sales_Revenue, fill = Region)) +
  geom_boxplot() +
  labs(
    title = "Sales Revenue Across Regions",
    x = "Region",
    y = "Sales Revenue"
  ) +
  theme_minimal()


# Testing Sales Differences Between Regions
region_anova <- aov(Sales_Revenue ~ Region, data = retail_transactions)

summary(region_anova)

# Testing Sales Differences Between Customer Types
customer_sales <- retail_transactions %>%
  group_by(Customer_Type) %>%
  summarise(
    Average_Sales = mean(Sales_Revenue),
    Total_Sales = sum(Sales_Revenue),
    Transaction_Count = n()
  )

print(customer_sales)

t.test(
  Sales_Revenue ~ Customer_Type,
  data = retail_transactions
)

# Analysing Sales Across Product Categories

category_sales <- retail_transactions %>%
  group_by(Product_Category) %>%
  summarise(
    Total_Sales = sum(Sales_Revenue),
    Average_Sales = mean(Sales_Revenue),
    Transaction_Count = n()
  )

print(category_sales)

ggplot(category_sales, aes(
  x = reorder(Product_Category, Total_Sales),
  y = Total_Sales
)) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(
    title = "Total Sales by Product Category",
    x = "Product Category",
    y = "Total Sales Revenue"
  ) +
  theme_minimal()

# Analysing Sales by Sales Channel

channel_sales <- retail_transactions %>%
  group_by(Sales_Channel) %>%
  summarise(
    Average_Sales = mean(Sales_Revenue),
    Total_Sales = sum(Sales_Revenue),
    Transaction_Count = n()
  )

print(channel_sales)

t.test(
  Sales_Revenue ~ Sales_Channel,
  data = retail_transactions
)

# Analysing Correlation

correlation_data <- retail_transactions %>%
  select(
    Units_Sold,
    Unit_Price,
    Discount,
    Advertising_Spend,
    Sales_Revenue,
    Profit,
    Customer_Age,
    Customer_Rating
  )

correlation_matrix <- cor(correlation_data, use = "complete.obs")

print(correlation_matrix)

# Splitting Dataset into Training and Testing Partitions

STUDENT_SEED <- 25221451

set.seed(STUDENT_SEED)

train_index <- createDataPartition(
  retail_transactions$Sales_Revenue,
  p = 0.80,
  list = FALSE
)

training_data <- retail_transactions[train_index, ]

testing_data <- retail_transactions[-train_index, ]

nrow(training_data)

nrow(testing_data)

# Developing Multiple Linear Regression Model

regression_model <- lm(
  Sales_Revenue ~ Advertising_Spend +
    Units_Sold +
    Unit_Price +
    Discount +
    Customer_Age +
    Customer_Type +
    Product_Category +
    Region +
    Sales_Channel +
    Customer_Rating,
  data = training_data
)

summary(regression_model)

# Checking Multicollinearity

vif(regression_model)

# Checking Regression Assumptions

par(mfrow = c(2, 2))

plot(regression_model)

par(mfrow = c(1, 1))

# Predicting Sales Revenue Using Testing Data

predicted_sales <- predict(
  regression_model,
  newdata = testing_data
)

actual_sales <- testing_data$Sales_Revenue

# Evaluating Regression Model

MAE <- mean(abs(actual_sales - predicted_sales))

RMSE <- sqrt(mean((actual_sales - predicted_sales)^2))

R_squared <- 1 - sum((actual_sales - predicted_sales)^2) /
  sum((actual_sales - mean(actual_sales))^2)

evaluation_results <- data.frame(
  Metric = c("MAE", "RMSE", "R-Squared"),
  Value = c(MAE, RMSE, R_squared)
)

print(evaluation_results)

# Comparing Actual and Predicted Sales Revenue

prediction_results <- data.frame(
  Actual_Sales = actual_sales,
  Predicted_Sales = predicted_sales
)

head(prediction_results)

ggplot(prediction_results, aes(
  x = Actual_Sales,
  y = Predicted_Sales
)) +
  geom_point(color = "steelblue", alpha = 0.6) +
  geom_abline(
    intercept = 0,
    slope = 1,
    color = "red",
    linetype = "dashed"
  ) +
  labs(
    title = "Actual vs Predicted Sales Revenue",
    x = "Actual Sales Revenue",
    y = "Predicted Sales Revenue"
  ) +
  theme_minimal()

# Analysing Advertising Expenditure and Sales Revenue

ggplot(retail_transactions, aes(
  x = Advertising_Spend,
  y = Sales_Revenue
)) +
  geom_point(alpha = 0.5, color = "steelblue") +
  geom_smooth(method = "lm", se = TRUE, color = "red") +
  labs(
    title = "Advertising Expenditure vs Sales Revenue",
    x = "Advertising Spend",
    y = "Sales Revenue"
  ) +
  theme_minimal()

advertising_model <- lm(
  Sales_Revenue ~ Advertising_Spend,
  data = training_data
)

summary(advertising_model)

# Analysing Monthly Sales Trends

monthly_sales <- retail_transactions %>%
  mutate(Month = floor_date(Date, "month")) %>%
  group_by(Month) %>%
  summarise(
    Total_Sales = sum(Sales_Revenue),
    Average_Sales = mean(Sales_Revenue),
    Transaction_Count = n()
  )

print(monthly_sales)

ggplot(monthly_sales, aes(
  x = Month,
  y = Total_Sales
)) +
  geom_line(color = "steelblue", linewidth = 1) +
  geom_point(color = "red") +
  labs(
    title = "Monthly Sales Revenue Trend",
    x = "Month",
    y = "Total Sales Revenue"
  ) +
  theme_minimal()

# Preparing Time Series Data

monthly_ts <- ts(
  monthly_sales$Total_Sales,
  frequency = 12,
  start = c(
    year(min(monthly_sales$Month)),
    month(min(monthly_sales$Month))
  )
)

plot(
  monthly_ts,
  main = "Monthly Sales Revenue Time Series",
  xlab = "Year",
  ylab = "Total Sales Revenue",
  col = "steelblue"
)

# Decomposing Sales Time Series

if (length(monthly_ts) >= 24) {
  sales_decomposition <- decompose(monthly_ts)
  
  plot(sales_decomposition)
}

# Analysing Time Series Components

if (length(monthly_ts) >= 24) {
  print(sales_decomposition$trend)
  print(sales_decomposition$seasonal)
  print(sales_decomposition$random)
}

# Analysing Sales Revenue by Payment Method

payment_sales <- retail_transactions %>%
  group_by(Payment_Method) %>%
  summarise(
    Total_Sales = sum(Sales_Revenue),
    Average_Sales = mean(Sales_Revenue),
    Transaction_Count = n()
  )

print(payment_sales)

# Analysing Profitability

profit_analysis <- retail_transactions %>%
  group_by(Product_Category) %>%
  summarise(
    Total_Profit = sum(Profit),
    Average_Profit = mean(Profit),
    Total_Sales = sum(Sales_Revenue)
  )

print(profit_analysis)

ggplot(profit_analysis, aes(
  x = reorder(Product_Category, Total_Profit),
  y = Total_Profit
)) +
  geom_col(fill = "darkseagreen") +
  coord_flip() +
  labs(
    title = "Total Profit by Product Category",
    x = "Product Category",
    y = "Total Profit"
  ) +
  theme_minimal()

# Time Series Analysis
##############################################################

# Loading and preparing the dataset

library(readr)
library(ggplot2)
library(forecast)

retail_daily_sales <- read_csv("E:/retail_daily_sales.csv")

retail_daily_sales$Date <- as.Date(
  retail_daily_sales$Date,
  format = "%d-%m-%Y"
)

retail_daily_sales <- retail_daily_sales[
  order(retail_daily_sales$Date),
]

str(retail_daily_sales)


# Visualising daily sales over time
ggplot(retail_daily_sales, aes(x = Date, y = Total_Sales)) +
  geom_line() +
  labs(
    title = "Daily Retail Sales Over Time",
    x = "Date",
    y = "Total Sales"
  ) +
  theme_minimal()


# Creating the time series
sales_ts <- ts(
  retail_daily_sales$Total_Sales,
  frequency = 7
)

# Time series decomposition

sales_decomposition <- stl(
  sales_ts,
  s.window = "periodic"
)

plot(sales_decomposition)

# Splitting into consecutive training and testing data (80:20)

n <- length(sales_ts)

train_size <- floor(0.80 * n)

train_data <- sales_ts[1:train_size]
test_data <- sales_ts[(train_size + 1):n]

length(train_data)
length(test_data)

# Building the ARIMA model

arima_model <- auto.arima(
  train_data,
  seasonal = TRUE
)

summary(arima_model)

# Forecasting the test period

sales_forecast <- forecast(
  arima_model,
  h = length(test_data)
)

plot(sales_forecast)

# Evaluating forecast performance

MAE <- mean(abs(test_data - sales_forecast$mean))

RMSE <- sqrt(
  mean((test_data - sales_forecast$mean)^2)
)

MAPE <- mean(
  abs((test_data - sales_forecast$mean) / test_data)
) * 100

MAE
RMSE
MAPE

# Comparing actual and forecast sales

comparison <- data.frame(
  Date = retail_daily_sales$Date[(train_size + 1):n],
  Actual_Sales = as.numeric(test_data),
  Forecast_Sales = as.numeric(sales_forecast$mean)
)

ggplot(comparison, aes(x = Date)) +
  geom_line(aes(y = Actual_Sales, colour = "Actual Sales")) +
  geom_line(aes(y = Forecast_Sales, colour = "Forecast Sales")) +
  labs(
    title = "Actual vs Forecast Daily Sales",
    x = "Date",
    y = "Total Sales",
    colour = "Sales Type"
  ) +
  theme_minimal()



# Residual diagnostic analysis

checkresiduals(arima_model)

model_residuals <- residuals(arima_model)

summary(model_residuals)

# Testing residual autocorrelation using Ljung-Box test
Box.test(
  model_residuals,
  lag = 14,
  type = "Ljung-Box",
  fitdf = 0
)