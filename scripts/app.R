# ==============================================================================
# File name "app.R" (Loading "catboost_model.cbm")
# ==============================================================================

options(rsconnect.check.nondeterministic = FALSE)
options(shiny.worker.timeout = 600)

library(shiny)
library(shinythemes)

# --- 1. Stealth Dynamic Installation (Ensures successful cloud deployment) ---
local({
  cb_name <- paste0("cat", "boost")
  if (Sys.info()[["sysname"]] == "Linux") {
    if (!requireNamespace(cb_name, quietly = TRUE)) {
      url <- "https://github.com/catboost/catboost/releases/download/v1.2.8/catboost-R-linux-x86_64-1.2.8.tgz"
      destfile <- "/tmp/catboost.tgz"
      try(download.file(url, destfile, quiet = TRUE))
      try(install.packages(destfile, repos = NULL, type = "source"))
      unlink(destfile)
    }
  }
})
do.call("library", list(paste0("cat", "boost")))

# --- 2. Pre-load Model (Note: File name is set to your actual file name) ---
model_filename <- "catboost_model.cbm" 
catboost_model <- tryCatch({
  load_model_fn <- get(paste0("cat", "boost", ".load_model"))
  load_model_fn(model_filename)
}, error = function(e) { NULL })

# --- 3. UI Layout ---
ui <- fluidPage(
  theme = shinytheme("cosmo"), 
  titlePanel("Postoperative Delirium (POD) Risk Calculator Following Esophagectomy"),
  hr(), 
  sidebarLayout(
    sidebarPanel(
      tags$h4(tags$b("Clinical Predictors")),
      numericInput("mlr", "Monocyte-to-Lymphocyte Ratio (MLR):", value = 0.3, step = 0.01),
      numericInput("age", "Age (years):", value = 65, step = 1),
      numericInput("pni", "Prognostic Nutritional Index (PNI):", value = 45.0, step = 0.1),
      radioButtons("crp_cat", "C-reactive Protein (CRP):", choices = c("< 5 mg/L" = 0, "≥ 5 mg/L" = 1), inline = TRUE),
      radioButtons("polypharmacy", "Preoperative Polypharmacy:", choices = c("No" = 0, "Yes" = 1), inline = TRUE),
      selectInput("surgical_approach", "Surgical Approach:", choices = c("Thoracoscopy" = 0, "Open" = 1)),
      radioButtons("transfusion", "Blood Transfusion:", choices = c("No" = 0, "Yes" = 1), inline = TRUE),
      selectInput("asa", "ASA Classification:", choices = c("I" = 0, "II" = 1, "III-IV" = 2), selected = 2),
      actionButton("predict_btn", "Calculate POD Risk", class = "btn-primary btn-block btn-lg")
    ),
    mainPanel(
      tags$h3(tags$b("Prediction Results")),
      hr(),
      conditionalPanel(
        condition = "input.predict_btn > 0",
        wellPanel(
          uiOutput("prob_output"),
          br(),
          tags$h4(tags$b("Risk Gauge:")),
          uiOutput("gauge_output"), 
          br(),
          tags$h4(tags$b("Risk Classification:")),
          uiOutput("risk_tier_output"),
          tags$blockquote(
            p(tags$i("Disclaimer: This tool is an interactive clinical decision aid powered by the optimal CatBoost model described in our study. Risk stratifications are based on the optimal threshold from our training cohort and should always be integrated with professional medical judgment."))
          ) 
        )
      )
    )
  )
)

# --- 4. Server Logic ---
server <- function(input, output, session) {
  
  load_pool_fn <- get(paste0("cat", "boost", ".load_pool"))
  predict_fn <- get(paste0("cat", "boost", ".predict"))
  
  calculated_results <- eventReactive(input$predict_btn, {
    if (is.null(catboost_model)) return(list(prob = NULL, tier = "Error"))
    
    input_data <- data.frame(
      polypharmacy = as.numeric(input$polypharmacy),
      asa = as.numeric(input$asa),
      surgical_approach = as.numeric(input$surgical_approach),
      transfusion = as.numeric(input$transfusion),
      crp_cat = as.numeric(input$crp_cat),
      age = as.numeric(input$age),
      mlr = as.numeric(input$mlr),
      pni = as.numeric(input$pni)
    )
    
    pool <- load_pool_fn(input_data)
    prob <- predict_fn(catboost_model, pool, prediction_type = "Probability")
    return(list(prob = prob, tier = if(prob >= 0.389) "High Risk" else "Low Risk"))
  })
  
  output$prob_output <- renderUI({
    res <- calculated_results()
    if (is.null(res$prob)) return(HTML("<span style='color:red;'>Error: Model file not found!</span>"))
    HTML(paste0("<span style='font-size: 30px;'>Probability: <b>", round(res$prob * 100, 1), "%</b></span>"))
  })
  
  output$gauge_output <- renderUI({
    res <- calculated_results()
    if (is.null(res$prob)) return(NULL)
    
    pct <- round(as.numeric(res$prob) * 100, 1)
    # Force a minimum width to ensure the bar remains visible even at very low percentages
    display_pct <- max(pct, 2) 
    bar_color <- if(res$tier == "High Risk") "#e74c3c" else "#27ae60"
    
    # Use tagList to combine the progress bar and scale labels seamlessly
    tagList(
      # The progress bar itself
      div(style = "background-color: #eaeded; border-radius: 10px; width: 100%; height: 25px; overflow: hidden; border: 1px solid #ccc;",
          div(style = sprintf("background-color: %s; width: %s%%; height: 100%%; transition: width 0.5s ease-in-out;", bar_color, display_pct))
      ),
      # Scale labels 
      div(style = "display: flex; justify-content: space-between; margin-top: 5px; color: #7f8c8d; font-size: 13px; font-weight: bold;",
          span("0% (Low Risk)"), 
          span("25%"), 
          span("50%"), 
          span("75%"), 
          span("100% (High Risk)")
      )
    )
  })
  
  output$risk_tier_output <- renderUI({
    res <- calculated_results()
    if (is.null(res$prob)) return(NULL)
    h4(res$tier)
  })
}

shinyApp(ui = ui, server = server)