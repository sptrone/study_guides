
#I. Introduction/Overview/Executive Summary
# a. Purpose
# The goal of this project is to create a system for recommending movies using the MovieLens dataset. I will use the MovieLens 10M dataset, which has about 10 million movie ratings from many users across many movies. Recommendation systems are used across tech platforms (Netflix, Spotify, etc.) so content can be personalized to the user. Specifically, I will create a machine learning algorithm that uses inputs in the training set to predict movie ratings in the test, or validation set. The goal is for this recommendation algorithm to predict movie ratings from users with high accuracy.
# 
# b. Approach
# To fulfill this purpose,  
# -Download the data, wrangle it (into the edx data set) as recommended by the course.
# - Then, I will split the edx data set into training and test sets. 
# -Conduct an exploratory data analysis (EDA) to examine and identify errors, outliers, patterns, and get a sense of what variables impact the ratings.
# -Within the EDA, I will clean the data (reformat the timestamp of the movie rating time, pull out the movie release year from the movie title, etc.)
# - Create predictive models (accounting for movie, user, and release year effects)
# - Regularize these predictive models, and tune them
# -Calculate the RMSE of the models along the way, and for the final, regularized model
# -Calculate the RMSE on edx and final_holdout_test to validate the model
# 
# 
# 
# II. Methods
# a. Data Download and Wrangling
# The initial data download code and wrangling is provided by the course instructions.

#First, install packages and ensure relevant libraries have been accessed
if(!require(tidyverse)) install.packages("tidyverse", repos = "http://cran.us.r-project.org")
if(!require(caret)) install.packages("caret", repos = "http://cran.us.r-project.org")

library(tidyverse)
library(caret)
##Second, download the MovieLens 10M dataset

# https://grouplens.org/datasets/movielens/10m/
# http://files.grouplens.org/datasets/movielens/ml-10m.zip

options(timeout = 120)

dl <- "ml-10M100K.zip"
if(!file.exists(dl))
  download.file("https://files.grouplens.org/datasets/movielens/ml-10m.zip", dl)

ratings_file <- "ml-10M100K/ratings.dat"
if(!file.exists(ratings_file))
  unzip(dl, ratings_file)

movies_file <- "ml-10M100K/movies.dat"
if(!file.exists(movies_file))
  unzip(dl, movies_file)

##Third, create the necessary datasets
ratings <- as.data.frame(str_split(read_lines(ratings_file), fixed("::"), simplify = TRUE),
                         stringsAsFactors = FALSE)
colnames(ratings) <- c("userId", "movieId", "rating", "timestamp")
ratings <- ratings %>%
  mutate(userId = as.integer(userId),
         movieId = as.integer(movieId),
         rating = as.numeric(rating),
         timestamp = as.integer(timestamp))

movies <- as.data.frame(str_split(read_lines(movies_file), fixed("::"), simplify = TRUE),
                        stringsAsFactors = FALSE)
colnames(movies) <- c("movieId", "title", "genres")
movies <- movies %>%
  mutate(movieId = as.integer(movieId))

movielens <- left_join(ratings, movies, by = "movieId")

# Fourth, subset the data. One dataset 'edx' will be used to make training and test sets, and to create the best algorithm. The other dataset is the final_holdout_test dataset, which is 10% of MovieLens data and is the validation/final hold-out test set.
set.seed(1, sample.kind="Rounding") # if using R 3.6 or later

test_index <- createDataPartition(y = movielens$rating, times = 1, p = 0.1, list = FALSE)
edx <- movielens[-test_index,]
temp <- movielens[test_index,]

# Make sure userId and movieId in final hold-out test set are also in edx set
final_holdout_test <- temp %>% 
  semi_join(edx, by = "movieId") %>%
  semi_join(edx, by = "userId")

# Add rows removed from final hold-out test set back into edx set
removed <- anti_join(temp, final_holdout_test)
edx <- rbind(edx, removed)

rm(dl, ratings, movies, test_index, temp, movielens, removed)

######Lastly, calculate the RMSE.
# as seen in the textbook, RMSE is calculated as follows
RMSE <- function(true_ratings, predicted_ratings){
  sqrt(mean((true_ratings - predicted_ratings)^2))
}





#Next, as the instructions recommend, we will split the edx dataset into training and test sets

set.seed(1,sample.kind="Rounding")
test_index_1 <- createDataPartition(y = edx$rating, times = 1, p = 0.1, list = FALSE)
train_set <- edx[-test_index_1,]
temp_1 <- edx[test_index_1,]

# Make sure userId and movieId in  test set are also in training set
test_set <- temp_1 %>% 
  semi_join(train_set, by = "movieId") %>%
  semi_join(train_set, by = "userId")

# Add rows removed from final hold-out test set back into edx set
removed <- anti_join(temp_1, test_set)
train_set <- rbind(train_set, removed)


rm(test_index_1, temp_1, removed)

RMSE <- function(true_ratings, predicted_ratings){
  sqrt(mean((true_ratings - predicted_ratings)^2))
}





#b. Data structure
#Before we conduct any data cleaning, we are going to examine the data structure to get a sense of what these data are telling us.

#View the first several rows
head(edx)
#What are the data dimensions?
##number of rows
nrow(edx)
##number of columns
ncol(edx)
#Get the structure of edx
str(edx)



#From this initial analysis of the data structure, we can see there are 9000055 rows and 6 columns.
#We can also see the variable type for each of the six variables that constitute columns in this dataframe.

#Next we will determine the number of unique users (via the userId column), movies (through the title column), #and genres (through the genres column). We will also calculate some basic descriptive statistics for ratings.

#number of unique users
length(unique(edx$userId))
#number of unique movies
length(unique(edx$movieId))
#number of unique genres
length(unique(edx$genres))

#Rating descriptive statistics

summary(edx$rating)


#We can see the range of ratings is from .5-5 stars. The average (mean) rating is 3.512, and the median rating is 4.0. Therefore, users tend to give high ratings to movies. It is important to understand this imbalance as my predictive models must account for the fact that users tend to rate movies highly.

#c. Data cleaning
#First we will check for NAs or missing values

anyNA(edx)
sum(is.na(edx))

#There are no 'NA' values.  We can now proceed with the rest of the data cleaning.


#We will now clean the timestamp column and calculate descriptive statistics.
#According to the README file of the movielens dataset, the timestamps indicate the number of seconds since midnight Coordinated Universal Time (UTC) on January 1st, 1970.
#We will now add a column for the movie release year and calculate descriptive statistics

library(lubridate)
#Convert from UTC timestamps to date-time format
edx <- edx %>%
  mutate(
    date_and_time_rating= as.Date(as.POSIXct(timestamp, origin = "1970-01-01")),
    #add a column for year 
    rating_year= year(date_and_time_rating)
  )
#calculate descriptive statistics for the year associated with the rating of each movie
summary(edx$rating_year)
#calculate descriptive statistics for the date and time associated with the rating of each movie
summary(edx$date_and_time_rating)




#We will now pull out the movie release year from the 'title' column

#make sure the release year is pulled from the 4 digits inside the parentheses in the title 


edx <- edx %>%
  #make the release year title  
  mutate(release_year = as.integer(str_extract(title, "(?<=\\()\\d{4}(?=\\))")))%>%
  #Move the release_year column to right after the title column (and right before the genres column) to keep the data frame organized
  relocate(release_year, .before = genres)

#Now do the same for the train_set
train_set <- train_set %>%
  mutate(release_year = as.integer(str_extract(title, "(?<=\\()\\d{4}(?=\\))")))


test_set <- test_set %>%
  mutate(release_year = as.integer(str_extract(title, "(?<=\\()\\d{4}(?=\\))")))




#First, we will make a bar plot to get a sense of the counts for each rating.


edx %>%
  ggplot(aes(x = factor(rating))) +
  geom_bar(fill = "blue") +
  labs(x = "Ratings", y = "Counts")


#We see there are a lot of high ratings.

#Next we will calculate the number of ratings per user.

num_ratings_per_user <- edx %>%
  group_by(userId) %>%
  summarize(num_ratings=n())%>%
  ungroup()

ggplot(num_ratings_per_user, aes(x=num_ratings)) +
  geom_histogram(bins=20, fill="blue", color = "white") +
  scale_x_log10() +
  labs(title= "Log number of ratings per user", 
       x = "Log Transformed Number of Ratings",
       y = "User Number")

summary(num_ratings_per_user)

#We see these data are skewed right. This means that most users give a small number of ratings, and a small number of users submit a large number of ratings. This skewed data represents an imbalance, since a small pool of very active users contribute much more information to the recommendation system than the majority of users. This imbalance is one reason that we will regularize our algorithm later in this assignment.




#Next we will examine the distribution of average rating by user.

average_rating_per_user <- edx %>%
  group_by(userId) %>%
  summarize(
    n_ratings = n(),
    average_rating = mean(rating)
  ) 

ggplot(average_rating_per_user, aes(x=average_rating))+
  geom_histogram(bins=30, fill="blue", color = "white") +
  labs(title= "Distribution of Average Ratings by User",
       x = "Average Rating",
       y ="Number of Users")

summary(average_rating_per_user)


#We see these data are slightly skewed left. Most users seem to rate movies between 3 and 4.


#Here we will calculate the number of ratings per movie. We are going to take the log of the number of ratings.

num_ratings_per_movie <- edx %>%
  group_by(movieId) %>%
  summarize(num_ratings=n())%>%
  ungroup()


ggplot(num_ratings_per_movie, aes(x=num_ratings)) +
  geom_histogram(bins=20, fill="blue", color = "white") +
  scale_x_log10() +
  labs(title= "Log number of ratings per movie", 
       x = "Log Transformed Number of Ratings",
       y = "Number of Movies")

summary(num_ratings_per_movie)

#We can see these data are skewed right. The majority of movies are rated extremely infrequently, and a few movies are very popular. The extreme imbalance in popularity among movies indicates that it would be very easy to overfit a predictive model for movie ratings. This further supports the use of regularized effect models.

#Here we will find the top ten most reviewed movie titles.

top_ten_reviewed_movies <- edx %>%
  group_by(title) %>%
  summarize(num_ratings = n()) %>%
  arrange(desc(num_ratings)) %>%
  slice_head(n = 10)

top_ten_reviewed_movies

#As we can see, all of these movies have between 24284-31362 ratings.


#Here we examine the top ten most and least popular genres/genre combinations (by number of movies)

top_ten_genres <- edx %>%
  group_by(genres) %>%
  summarize(num_movies = n_distinct(movieId)) %>%
  arrange(desc(num_movies)) %>%
  slice_head(n = 10)

top_ten_genres

# bottom ten genres
bottom_ten_genres <- edx %>%
  group_by(genres) %>%
  summarize(num_movies = n_distinct(movieId)) %>%
  arrange(num_movies) %>%
  slice_head(n = 10)

bottom_ten_genres

#We can see a big difference in the number of movies per the most and least popular genres/genre combinations. This imbalance could be a contributing factor to model variability.



#Here we examine the ten movie release years with the highest number of movies.

top_ten_movie_release_year <- edx %>%
  group_by(release_year) %>%
  summarize(num_movies = n_distinct(movieId)) %>%
  arrange(desc(num_movies)) %>%
  slice_head(n = 10)
top_ten_movie_release_year

#We can see these release years range from 1995-2007


#Here we examine the average rating by movie release year, and only present the top ten average ratings.

#top ten
ave_rating_by_movie_release_year <- edx %>%
  group_by(release_year) %>%
  summarize(
    n_ratings = n(),
    average_rating = mean(rating)
  ) %>%
  slice_max(average_rating, n = 10)
ave_rating_by_movie_release_year


#We see these movie release years range from 1927-1962, the number of ratings ranges from 4133-33622, and the average ratings range from 3.989813-4.053341.



#d. EDA (data exploration and visualization)
#Now that we have gotten a basic sense of the data set and cleaned it, we will continue to explore these data. This EDA will inform our modeling approach.

#First we will examine how date and time of when a rating was made impacts the number of ratings. 

date_time_num_ratings <- edx %>%
  group_by(date_and_time_rating) %>%
  summarize(
    n_ratings = n(),
    average_rating = mean(rating)
    
  )

date_time_num_ratings

ggplot(date_time_num_ratings,
       aes(x = date_and_time_rating,
           y=n_ratings )) +
  
  geom_line(color = "blue") +
  
  geom_point(color = "blue") +
  geom_smooth(color = "black",
              se= FALSE) +
  
  labs(
    title = "Number of Ratings over Time",
    x = "Date",
    y = "Number of Ratings")

#It is hard to elucidate findings from this graph, so we are going to take the log base ten of the number of ratings.
ggplot(date_time_num_ratings,
       aes(x = date_and_time_rating,
           y=n_ratings )) +
  
  geom_line(color = "blue") +
  
  geom_point(color = "blue") +
  geom_smooth(color = "black",
              se= FALSE) +
  scale_y_log10() +
  labs(
    title = "Number of Ratings over Time",
    x = "Date",
    y = "Log Number of Ratings")



#We can see there is more substantial variation in the number of ratings over time, but by the early 2000's the variation largely flattens out.

#Next, we will make a time series plot of number of ratings by movie release year. We will take the log of the number of ratings to make the graph more readable.

date_time_release_year <- edx %>%
  group_by(release_year) %>%
  summarize(
    n_ratings = n(),
    average_rating = mean(rating)
)
ggplot(date_time_release_year,
        aes(x = release_year,
             y=n_ratings )) +
             
        geom_line(color = "blue") +
        
        geom_point(color = "blue") +
        geom_smooth(color = "black",
        se= FALSE) +
        scale_y_log10() +
        labs(
          title = "Number of Ratings over Release Year",
          x = "Release Year",
          y = "Log Number of Ratings")


#We can see the number of ratings for the most part increases by release year, but in more recent release years the trend starts to flatten out, and the actual logged number of ratings (the blue line) decreases. The black line (the smoothed trend), is ever so slightly concave, but largely flat from 2000-2010.


#Now we will examine how average ratings vary by movie release year

#Time series plot of average number of ratings by movie release year.
ggplot(date_time_release_year,
        aes(x = release_year,
             y=average_rating )) +
             
        geom_line(color = "blue") +
        
        geom_point(color = "blue") +
        geom_smooth(color = "black",
        se= FALSE) +
       
        labs(
          title = "Average Ratings by Release Year",
          x = "Release Year",
          y = "Average Rating")

#We see that there is year-by-year variation in the observed data (blue line), which is the average rating by movie release year. The smoothed trend (black line), shows that average rating increases by year, but by around 1940 average rating decreases by year, and this trend gets steeper over time.

#Now we are going to look at number of movies released across the years.

num_movies_released_across_time <- edx %>%
  group_by(release_year) %>%
  summarize(num_movies = n_distinct(movieId))
  
ggplot(num_movies_released_across_time,
  aes(x=release_year,
      y= num_movies)) +
             
        geom_line(color = "blue") +
        
        geom_point(color = "blue") +
        geom_smooth(color = "black",
        se= FALSE) +

        labs(
        title = "Number of Movies Released over Time",
        x= "Release Year",
        y = "Number of Movies Released")

#We see the number of movies released over time generally increased, and increased more sharply starting after 1970.

#This EDA demonstrated that there is a lot of variability across movies, users and release years. Therefore, the modeling approach will consider these factors.



#f. modeling approach
#Now that we have conducted our EDA, we can create different models that speak to the movie, user, and release year effect.



#III. Results

#First we take the average of all ratings. We are using the train_set of the edx database as the instructions suggest to train our model. 

#Calculate the global average rating
mu <- mean(train_set$rating, na.rm= TRUE)
mu
#then we calculate the baseline RMSE
naive_rmse <- RMSE(test_set$rating, mu)

#Create a table to display the results
rmse_results <- tibble(
method = character(),
RMSE = numeric()
)

#Add a row to this table of the RMSE of this model
rmse_results <- bind_rows(
  rmse_results,
    tibble(method = "Naive RMSE",
    RMSE = naive_rmse)
  )
rmse_results

#The baseline analysis of the mean RMSE is a prediction of all ratings using the global mean. Evidently, this is a poor approach since it ignores other variables that impact ratings, such as differences among movies and users,


#Next, we are going to make a model that accounts for the fact that movies are rated differently. Note that this code is similar to textbook code, but I develop it further through ensuring any NAs are taken care of.

#Calculate the movie effect model
movie_average <- train_set  %>% 
     group_by(movieId) %>% 
     summarize(av_rating_movie_i = mean(rating - mu))

#Make predictions on the test set
predicted_ratings <-test_set %>% 
  left_join(movie_average, by = "movieId") %>%
  mutate(
      av_rating_movie_i = ifelse(is.na(av_rating_movie_i), 0, av_rating_movie_i),
      pred = mu + av_rating_movie_i
  )  %>%
  pull(pred)
  
#Calculate the RMSE
movie_effect_rmse<- RMSE(test_set$rating, predicted_ratings)


#Add a row to this table of the RMSE of this model
rmse_results <- bind_rows(
  rmse_results,
    tibble(method = "Model 1 (Movie Effect)",
    RMSE = movie_effect_rmse)
  )
rmse_results

#We see the RMSE is 0.9429615, which has decreased from the naive model, but it is still too high. We must consider other factors that introduce variation in ratings, such as users.

#We are now going to look at the movie and user effect.

#Calculate the user effect model
user_average <- train_set  %>% 
     left_join(movie_average, by = "movieId") %>%
     group_by(userId) %>% 
  summarize(user_effect = mean(rating - mu - av_rating_movie_i))
 
#Make predictions on the test set 
  predicted_ratings <- test_set %>% 
  left_join(movie_average, by = "movieId") %>%
  left_join(user_average, by = "userId") %>%
  mutate(
    av_rating_movie_i = ifelse(is.na(av_rating_movie_i), 0, av_rating_movie_i),
    user_effect = ifelse(is.na(user_effect), 0, user_effect),
    pred = mu + av_rating_movie_i + user_effect
    ) %>%
  pull(pred)
#Calculate the RMSE
model_2_rmse <- RMSE(test_set$rating, predicted_ratings)
#Add a row to this table of the RMSE of this model
rmse_results <- bind_rows(
  rmse_results,
  tibble(method = "Movie + User Effects Model", RMSE = model_2_rmse)
)

rmse_results


#The RMSE has decreased to 0.8646843, which is technically low enough, but I must develop my approach above and beyond the course code by considering other effects. Since examining user effects in the model improved the prediction accuracy, it is clear that user effects impact ratings, such as some users rating movies typically higher or typically lower than the average rating.


#Now we will look at the movie, user, and movie release year. Examining the movie release year is above and beyond the course code.

#Calculate the release year effect model
release_av <- train_set  %>% 
    left_join(movie_average, by = "movieId") %>%
    left_join(user_average, by = "userId") %>%
     group_by(release_year) %>% 
  summarize(release_effect = mean(rating - mu - av_rating_movie_i - user_effect))
 
#Develop predictions in the test set 
  predicted_ratings <- test_set %>% 
    left_join(movie_average, by = "movieId") %>%
    left_join(user_average, by = "userId") %>%
    left_join(release_av, by = "release_year") %>%
    mutate(
      av_rating_movie_i = ifelse(is.na(av_rating_movie_i), 0, av_rating_movie_i),
      user_effect = ifelse(is.na(user_effect), 0, user_effect),
      release_effect = ifelse(is.na(release_effect), 0, release_effect),
      pred = mu + av_rating_movie_i + user_effect + release_effect) %>%
  pull(pred)

  #Calculate the RMSE
model_3_rmse <- RMSE(test_set$rating, predicted_ratings)

#Add a row to this table of the RMSE of this model
rmse_results <- bind_rows(
  rmse_results,
  tibble(method = "Movie + User + Release Year Effects Model", RMSE = model_3_rmse)
)

rmse_results

#Accounting for release year likely improved the model because production quality, filmmaking style, and visual effects have changed over time. Therefore, release year is an informative predictor. Our RMSE is low enough for this assignment(0.8643301). 


#Even though our RMSE is low enough to meet the requirements of this assignment (meaning prediction accuracy improved with our movie, user, and release-year effect model), these models could overfit since there are users who rate very few movies, and movies with very few ratings. Regularization decreases extreme effect estimates towards zero given small sample sizes.

#Here we will tune and regularize our model.


##Make a sequence of lambda values to test
lambdas <- seq(0, 5, 0.5)  # for tuning

#Compute the overall mean
mu <- mean(train_set$rating)

#Write a function that replaces any NA values with 0s. Since we did so many left_joins earlier, we want to make sure that any movies, users, and release years that were only in either the test or training sets do not mess up our final predictions.
get_effect <- function(data, effect_col) {
  data[[effect_col]] <- ifelse(is.na(data[[effect_col]]), 0, data[[effect_col]])
  data[[effect_col]]
} 

#Now we build the model for each value of lambda

fit_model <- function(lambda) {
#Movie effect (regularized)
movie_reg <- train_set %>%
  group_by(movieId) %>%
  summarize(
    av_rating_movie_i = sum(rating - mu) / (n() + lambda),
    .groups = "drop")

#User effect (regularized)
user_reg <- train_set %>%
    left_join(movie_reg, by = "movieId") %>%
    group_by(userId) %>%
    summarize(user_effect = sum(rating - mu - av_rating_movie_i) / (n() + lambda), .groups = "drop")


#Movie release year effect (regularized)
release_av <- train_set %>%
    left_join(movie_reg, by = "movieId") %>%
    left_join(user_reg, by = "userId") %>%
    group_by(release_year) %>%
    summarize(release_effect = sum(rating - mu - av_rating_movie_i - user_effect) / (n() + lambda), .groups = "drop")


#Calculate predicted ratings on the test set for all effects (movie, user, release)
 preds <- test_set %>%
    left_join(movie_reg, by = "movieId") %>%
    left_join(user_reg, by = "userId") %>%
    left_join(release_av, by = "release_year") %>%
    mutate(
      av_rating_movie_i = ifelse(is.na(av_rating_movie_i), 0, av_rating_movie_i),
      user_effect = ifelse(is.na(user_effect), 0, user_effect),
      release_effect = ifelse(is.na(release_effect), 0, release_effect),
      pred = mu + av_rating_movie_i + user_effect + release_effect
    ) %>%
    pull(pred)

#Calculate the RMSE
 RMSE(test_set$rating, preds)
}

#Now we will tune lambda, and calculate which value of lambda is best and which RMSE is the best
rmses <- sapply(lambdas, fit_model)

#Plot the rmses
tibble(lambda = lambdas, RMSE = rmses) %>%
  ggplot(aes(lambda, RMSE)) +
  geom_line() +
  geom_point() +
  labs(title = "RMSE by Lambda Value")





#The tiny lambda values overfit the model to scattered observations, while the very large lambda values shrink the effects in the direction of zero. Therefore, the best lambda value is a compromise between flexibility and generalization.

#Here we find the best lambda and rmse and add these results to our table.

#Find the best lambda and rmse
best_lambda <- lambdas[which.min(rmses)]
best_rmse <- min(rmses)
best_lambda


#Now we will add a row to our table to the show the RMSE of this regularized model
rmse_results <- bind_rows(
  rmse_results,
  tibble(
    method = "Regularized Movie + User + Release Year Effects Model",
    RMSE = best_rmse
  )
)

rmse_results


#The tuning curve demonstrates that moderate regularization minimized prediction error by balancing model flexibility and overfitting.

#We can see our RMSE has improved to 0.8638379.

#Now we are going to essentially repeat our earlier analyses on the whole edx data set. Specifically, we are going to use the optimal lambda (as found earlier), retrain our final regularized model, fit that model on the whole edx data set, and prepare final_holdout_test through stripping out the release year from the movie title.


#First, we take the average of all ratings in edx

mu_final <- mean(edx$rating)

#Next, we strip out release year from movie title in final_holdout_test, just as we did for edx
final_holdout_test <- final_holdout_test %>%
  mutate(
    release_year = as.integer(str_extract(title, "(?<=\\()\\d{4}(?=\\))"))
  )

# Movie effect (regularized) with best lambda
movie_reg_final <- edx %>%
  group_by(movieId) %>%
  summarize(
    av_rating_movie_i = sum(rating - mu_final) / (n() + best_lambda)
  )

# User effect (regularized) with best lambda
user_reg_final <- edx %>%
  left_join(movie_reg_final, by = "movieId") %>%
  group_by(userId) %>%
  summarize(
    user_effect = sum(rating - mu_final - av_rating_movie_i) / (n() + best_lambda)
  )

#Release year effect (regularized) with best lambda
release_reg_final <- edx %>%
  mutate(
    release_year = as.integer(str_extract(title, "(?<=\\()\\d{4}(?=\\))"))
  ) %>%
  left_join(movie_reg_final, by = "movieId") %>%
  left_join(user_reg_final, by = "userId") %>%
  group_by(release_year) %>%
  summarize(
    release_effect = sum(rating - mu_final - av_rating_movie_i - user_effect) /
      (n() + best_lambda)
  )

#Here we present the results of our regularized model with the best lambda.
 
#Now we will validate our model with final_holdout_test.


#
#First we will predict the movie+user+release_year effect with final_holdout_test
final_predictions <- final_holdout_test %>%
  left_join(movie_reg_final, by = "movieId") %>%
  left_join(user_reg_final, by = "userId") %>%
  left_join(release_reg_final, by = "release_year") %>%
  mutate(
    av_rating_movie_i = ifelse(is.na(av_rating_movie_i), 0, av_rating_movie_i),
    user_effect = ifelse(is.na(user_effect), 0, user_effect),
    release_effect = ifelse(is.na(release_effect), 0, release_effect),
    pred = mu_final + av_rating_movie_i + user_effect + release_effect
  ) %>%
  pull(pred)

#Now we will calculate the final rmse

final_rmse <- RMSE(final_holdout_test$rating, final_predictions)

final_rmse

#We will add this final rmse calculation to the table we made earlier
rmse_results <- bind_rows(
  rmse_results,
  tibble(
    method = "Final Holdout Test RMSE",
    RMSE = final_rmse
  )
)

# Display the table
rmse_results

 


 #Table 1 summarizes the predictive performance of all evaluated models.


library(knitr)
#Table 1
kable(rmse_results)


#We can see from Table 1 that each model decreased the RMSE, i.e decreasing the prediction error. This shows that movie specific and user preferences make substantial contributions to variabilities in ratings. The release year contributes only somewhat to rating variability.
 
 
 
 

#IV. Conclusion
#We have built a predictive model of movie ratings that fulfills the requirements of this report. Regularization made further improvements upon the performance of the models through reducing overfitting. Some limitations include the fact that other factors were not considered, such as genre, movie age, etc. Other limitations incldue the lack of laten-factor methods used, such as principal component analysis and singular value decomposition. Future work could also include developing a more advanced algorithm, such as random forest, or through more advanced matrix factorization. 